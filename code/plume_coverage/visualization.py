"""Plotly animation + matplotlib static figures for coverage runs."""

from __future__ import annotations

from typing import Dict, List
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import ArenaConfig
from .voronoi import bounded_voronoi_polygons

ROBOT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]


def _color(i: int) -> str:
    return ROBOT_COLORS[i % len(ROBOT_COLORS)]


def _voronoi_edges_xy(positions: np.ndarray, arena: ArenaConfig):
    xs, ys = [], []
    for poly in bounded_voronoi_polygons(positions, arena):
        if len(poly) < 3:
            continue
        # order vertices by angle so the polygon is drawn correctly
        c = poly.mean(axis=0)
        order = np.argsort(np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0]))
        ring = np.vstack([poly[order], poly[order][:1]])
        xs += ring[:, 0].tolist() + [None]
        ys += ring[:, 1].tolist() + [None]
    return xs, ys


def _trail_xy(P_hist: np.ndarray, idx: np.ndarray, upto: int, i: int, tail: int | None):
    """Trail of robot i up to log sample ``upto``, sampled at the frame indices."""
    pts = idx[idx <= upto]
    if tail is not None:
        pts = pts[-tail:]
    seg = np.round(P_hist[np.append(pts, upto), i], 4)
    return seg[:, 0], seg[:, 1]


def make_animation(log: Dict[str, np.ndarray], domain, phi_grid: np.ndarray, density,
                   arena: ArenaConfig, n_frames: int = 150, trail: int | None = None,
                   title: str = "Decentralized Lloyd coverage — known plume field") -> go.Figure:
    """Interactive animation: density heatmap, robots, centroids, Voronoi cells, trails,
    plus cost H(t) and max ||p - C|| subplots with a moving time cursor."""
    t = log["t"]
    P = log["positions"]
    C = log["centroids"]
    H = log["cost"]
    E = log["max_centroid_error"]
    T, N, _ = P.shape
    idx = np.unique(np.linspace(0, T - 1, min(n_frames, T)).round().astype(int))

    fig = make_subplots(rows=2, cols=2, column_widths=[0.68, 0.32],
                        specs=[[{"rowspan": 2}, {}], [None, {}]],
                        subplot_titles=("Arena", "Coverage cost H(t)", "max ‖p − C‖ (m)"),
                        horizontal_spacing=0.08, vertical_spacing=0.14)

    # --- static traces ----------------------------------------------------
    Z = phi_grid.reshape(domain.shape)
    fig.add_trace(go.Heatmap(x=domain.xs, y=domain.ys, z=Z, colorscale="YlOrRd",
                             colorbar=dict(title="φ(q)", x=0.6, len=0.9), zsmooth="best",
                             hovertemplate="x=%{x:.2f}<br>y=%{y:.2f}<br>φ=%{z:.3f}<extra></extra>"),
                  row=1, col=1)
    th = np.linspace(0, 2 * np.pi, 80)
    for k, (m, v) in enumerate(zip(density.means, density.variances)):
        s = np.sqrt(v)
        fig.add_trace(go.Scatter(x=m[0] + s * np.cos(th), y=m[1] + s * np.sin(th), mode="lines",
                                 line=dict(color="black", dash="dot", width=1),
                                 name="plume 1σ" if k == 0 else None, showlegend=(k == 0),
                                 hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=H, mode="lines", line=dict(color="#333"),
                             showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=t, y=E, mode="lines", line=dict(color="#333"),
                             showlegend=False), row=2, col=2)
    n_static = len(fig.data)

    # --- dynamic traces (updated by frames) --------------------------------
    def dynamic_traces(f: int) -> List[go.Scatter]:
        vx, vy = _voronoi_edges_xy(P[f], arena)
        vx = [None if v is None else round(v, 4) for v in vx]
        vy = [None if v is None else round(v, 4) for v in vy]
        tr = [go.Scatter(x=vx, y=vy, mode="lines", line=dict(color="rgba(30,30,30,0.7)", width=1.2),
                         name="Voronoi cells", hoverinfo="skip")]
        for i in range(N):
            tx, ty = _trail_xy(P, idx, f, i, trail)
            tr.append(go.Scatter(x=tx, y=ty, mode="lines", line=dict(color=_color(i), width=1.5),
                                 showlegend=False, hoverinfo="skip"))
        tr.append(go.Scatter(x=np.round(C[f, :, 0], 4), y=np.round(C[f, :, 1], 4), mode="markers", name="centroids C_j",
                             marker=dict(symbol="x", size=8, color="black"),
                             hovertemplate="C=(%{x:.2f}, %{y:.2f})<extra></extra>"))
        tr.append(go.Scatter(x=np.round(P[f, :, 0], 4), y=np.round(P[f, :, 1], 4), mode="markers+text", name="robots",
                             text=[str(i) for i in range(N)], textposition="top center",
                             marker=dict(size=13, color=[_color(i) for i in range(N)],
                                         line=dict(color="white", width=1.5)),
                             hovertemplate="robot %{text}<br>(%{x:.2f}, %{y:.2f})<extra></extra>"))
        tr.append(go.Scatter(x=[t[f]], y=[H[f]], mode="markers", marker=dict(size=9, color="red"),
                             showlegend=False))
        tr.append(go.Scatter(x=[t[f]], y=[E[f]], mode="markers", marker=dict(size=9, color="red"),
                             showlegend=False))
        return tr

    first = dynamic_traces(idx[0])
    rows_cols = [(1, 1)] * (len(first) - 2) + [(1, 2), (2, 2)]
    for tr, (r, c) in zip(first, rows_cols):
        fig.add_trace(tr, row=r, col=c)
    dyn_ids = list(range(n_static, len(fig.data)))

    frames = [go.Frame(data=dynamic_traces(f), traces=dyn_ids, name=f"{t[f]:.2f}")
              for f in idx]
    fig.frames = frames

    fig.update_xaxes(range=[arena.x_min, arena.x_max], title="x (m)", row=1, col=1,
                     constrain="domain")
    fig.update_yaxes(range=[arena.y_min, arena.y_max], title="y (m)", row=1, col=1,
                     scaleanchor="x", scaleratio=1)
    fig.update_xaxes(title="t (s)", row=2, col=2)
    fig.update_yaxes(type="log", row=2, col=2)

    fig.update_layout(
        title=title, height=640, width=1350, template="plotly_white",
        legend=dict(orientation="h", y=1.085, x=0.17, xanchor="left", yanchor="middle"),
        updatemenus=[dict(type="buttons", x=0.0, y=1.09, xanchor="left", direction="left",
                          buttons=[
                              dict(label="▶ Play", method="animate",
                                   args=[None, dict(frame=dict(duration=60, redraw=True),
                                                    fromcurrent=True, transition=dict(duration=0))]),
                              dict(label="❚❚ Pause", method="animate",
                                   args=[[None], dict(frame=dict(duration=0, redraw=False),
                                                      mode="immediate")])])],
        sliders=[dict(active=0, x=0.0, len=0.62, y=-0.02, currentvalue=dict(prefix="t = ", suffix=" s"),
                      steps=[dict(method="animate", label=fr.name,
                                  args=[[fr.name], dict(mode="immediate",
                                                        frame=dict(duration=0, redraw=True),
                                                        transition=dict(duration=0))])
                             for fr in frames])],
    )
    return fig


# ---------------------------------------------------------------------------
# Static figures (matplotlib) for reports
# ---------------------------------------------------------------------------

def save_static_figures(log: Dict[str, np.ndarray], domain, phi_grid: np.ndarray, density,
                        arena: ArenaConfig, out_dir: str) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import os

    P, C, t = log["positions"], log["centroids"], log["t"]
    Z = phi_grid.reshape(domain.shape)
    ext = [arena.x_min, arena.x_max, arena.y_min, arena.y_max]
    paths = []

    def arena_ax(ax, f, label):
        ax.imshow(Z, origin="lower", extent=ext, cmap="YlOrRd", alpha=0.9)
        for poly in bounded_voronoi_polygons(P[f], arena):
            if len(poly) < 3:
                continue
            c = poly.mean(axis=0)
            o = np.argsort(np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0]))
            ring = np.vstack([poly[o], poly[o][:1]])
            ax.plot(ring[:, 0], ring[:, 1], "k-", lw=0.8)
        for i in range(P.shape[1]):
            ax.plot(P[f, i, 0], P[f, i, 1], "o", color=_color(i), ms=8, mec="w")
        ax.plot(C[f, :, 0], C[f, :, 1], "kx", ms=6)
        ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_aspect("equal")
        ax.set_title(f"{label} (t = {t[f]:.1f} s)")
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    arena_ax(axs[0], 0, "Initial configuration")
    arena_ax(axs[1], len(t) - 1, "Final configuration")
    fig.tight_layout()
    p = os.path.join(out_dir, "initial_final_configuration.png"); fig.savefig(p, dpi=150); paths.append(p)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.imshow(Z, origin="lower", extent=ext, cmap="YlOrRd", alpha=0.85)
    for i in range(P.shape[1]):
        ax.plot(P[:, i, 0], P[:, i, 1], "-", color=_color(i), lw=1.5)
        ax.plot(P[0, i, 0], P[0, i, 1], "s", color=_color(i), ms=6, mec="k")
        ax.plot(P[-1, i, 0], P[-1, i, 1], "o", color=_color(i), ms=8, mec="w")
    ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_aspect("equal")
    ax.set_title("Robot trajectories (■ start, ● end)")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    fig.tight_layout()
    p = os.path.join(out_dir, "trajectories.png"); fig.savefig(p, dpi=150); paths.append(p)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    axs[0].plot(t, log["cost"]); axs[0].set_title("Coverage cost H(t)"); axs[0].set_xlabel("t (s)")
    axs[1].semilogy(t, log["max_centroid_error"]); axs[1].set_title("max ‖p_j − C_j‖ (m)")
    axs[1].set_xlabel("t (s)")
    axs[2].plot(t, log["min_distance"]); axs[2].set_title("min inter-robot distance (m)")
    axs[2].set_xlabel("t (s)")
    for a in axs:
        a.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(out_dir, "metrics.png"); fig.savefig(p, dpi=150); paths.append(p)
    plt.close(fig)
    return paths
