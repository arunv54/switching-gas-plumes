"""Plotly animation and static figures for the switching-plume mission."""

from __future__ import annotations

from typing import Dict, List
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import MissionConfig
from .density import GaussianPlumeField
from .schedule import PlumeSchedule
from .voronoi import bounded_voronoi_polygons

PLUME_COLORS = ["#1f6fd1", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
SURVEY_COLOR = "#555555"


def role_color(role: int) -> str:
    return SURVEY_COLOR if role < 0 else PLUME_COLORS[role % len(PLUME_COLORS)]


def _ring(poly: np.ndarray) -> np.ndarray:
    c = poly.mean(axis=0)
    o = np.argsort(np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0]))
    return np.vstack([poly[o], poly[o][:1]])


def _team_edges(P: np.ndarray, roles: np.ndarray, role: int, arena):
    idx = np.flatnonzero(roles == role)
    xs, ys = [], []
    if len(idx) == 0:
        return xs, ys
    if len(idx) == 1:  # single robot: its cell is the whole arena
        a = arena
        return ([a.x_min, a.x_max, a.x_max, a.x_min, a.x_min, None],
                [a.y_min, a.y_min, a.y_max, a.y_max, a.y_min, None])
    for poly in bounded_voronoi_polygons(P[idx], arena):
        if len(poly) < 3:
            continue
        r = np.round(_ring(poly), 4)
        xs += r[:, 0].tolist() + [None]
        ys += r[:, 1].tolist() + [None]
    return xs, ys


def make_mission_animation(log: Dict[str, np.ndarray], domain, schedule: PlumeSchedule,
                           cfg: MissionConfig, frames_per_second: float = 2.0,
                           trail_seconds: float = 12.0) -> go.Figure:
    t, P, R, E = log["t"], log["positions"], log["roles"], log["event"]
    C = log["centroids"]
    near, err = log["near_count"], log["tracker_error"]
    T, N, _ = P.shape
    K = near.shape[1]
    arena = cfg.arena
    n_fr = int(t[-1] * frames_per_second) + 1
    idx = np.unique(np.searchsorted(t, np.linspace(0, t[-1], n_fr)).clip(0, T - 1))
    trail_n = max(1, int(trail_seconds * frames_per_second))
    cap = cfg.tasks.robots_per_plume
    rel = schedule.release_times

    fig = make_subplots(rows=2, cols=2, column_widths=[0.66, 0.34],
                        specs=[[{"rowspan": 2}, {}], [None, {}]],
                        subplot_titles=("Arena", f"Robots within {cfg.tasks.near_plume_sigmas:g}σ of each fume (cap = {cap})",
                                        "Tracker distance to its fume centre (m)"),
                        horizontal_spacing=0.07, vertical_spacing=0.16)

    # ---- static: one heatmap per release (visibility toggled by frames) ----
    heat_ids = []
    for ev in schedule.events:
        fld = GaussianPlumeField(ev.field.means, ev.field.variances, ev.field.weights,
                                 floor=cfg.tasks.survey_floor)
        Z = fld(domain.points).reshape(domain.shape)
        fig.add_trace(go.Heatmap(x=domain.xs, y=domain.ys, z=np.round(Z, 3), colorscale="YlOrRd",
                                 zmin=0, zmax=1.0 + cfg.tasks.survey_floor, zsmooth="best",
                                 showscale=True, visible=(ev.index == 0),
                                 colorbar=dict(title="φ(q)", x=0.6, len=0.9),
                                 hovertemplate="φ=%{z:.3f}<extra></extra>"), row=1, col=1)
        heat_ids.append(len(fig.data) - 1)

    # ---- static: right-hand time series ----
    for m in range(K):
        fig.add_trace(go.Scatter(x=t, y=near[:, m], mode="lines", line=dict(color=PLUME_COLORS[m], width=1.6),
                                 name=f"fume {m + 1} team", legendgroup=f"p{m}"), row=1, col=2)
    fig.add_trace(go.Scatter(x=[0, t[-1]], y=[cap, cap], mode="lines", line=dict(color="black", dash="dash"),
                             name="cap", showlegend=False), row=1, col=2)
    for i in range(N):
        e = err[:, i]
        roles_i = R[:, i]
        for m in range(K):
            y = np.where(roles_i == m, e, np.nan)
            if np.all(np.isnan(y)):
                continue
            fig.add_trace(go.Scatter(x=t, y=y, mode="lines", line=dict(color=PLUME_COLORS[m], width=1),
                                     showlegend=False, hoverinfo="skip", opacity=0.7), row=2, col=2)
    for tr in rel[1:]:
        for row in (1, 2):
            fig.add_vline(x=tr, line=dict(color="gray", dash="dot", width=1), row=row, col=2)
    n_static = len(fig.data)

    # ---- dynamic ----
    th = np.linspace(0, 2 * np.pi, 60)

    def dyn(f: int) -> List:
        k = int(E[f])
        ev = schedule.events[k]
        out = []
        # plume rings (no-entry radius)
        for m in range(K):
            if m < ev.field.n_plumes:
                rad = cfg.tasks.near_plume_sigmas * np.sqrt(ev.field.variances[m])
                mu = ev.field.means[m]
                out.append(go.Scatter(x=np.round(mu[0] + rad * np.cos(th), 4), y=np.round(mu[1] + rad * np.sin(th), 4),
                                      mode="lines", line=dict(color=PLUME_COLORS[m], dash="dot", width=1.5),
                                      showlegend=False, hoverinfo="skip"))
            else:
                out.append(go.Scatter(x=[], y=[], showlegend=False))
        # team Voronoi cells
        for role in [*range(K), -1]:
            vx, vy = _team_edges(P[f], R[f], role, arena)
            out.append(go.Scatter(x=vx, y=vy, mode="lines", line=dict(color=role_color(role), width=1),
                                  opacity=0.55, showlegend=False, hoverinfo="skip"))
        # trails
        past = idx[idx <= f][-trail_n:]
        for i in range(N):
            seg = np.round(P[np.append(past, f), i], 4)
            out.append(go.Scatter(x=seg[:, 0], y=seg[:, 1], mode="lines",
                                  line=dict(color=role_color(int(R[f, i])), width=1.3),
                                  opacity=0.6, showlegend=False, hoverinfo="skip"))
        # centroids and robots
        out.append(go.Scatter(x=np.round(C[f, :, 0], 4), y=np.round(C[f, :, 1], 4), mode="markers",
                              marker=dict(symbol="x", size=6, color="black"), name="centroids",
                              hoverinfo="skip"))
        cols = [role_color(int(r)) for r in R[f]]
        syms = ["circle" if r >= 0 else "square" for r in R[f]]
        labels = [f"{i}" for i in range(N)]
        roles_txt = [("surveyor" if r < 0 else f"tracker fume {r + 1}") for r in R[f]]
        out.append(go.Scatter(x=np.round(P[f, :, 0], 4), y=np.round(P[f, :, 1], 4), mode="markers+text",
                              text=labels, textposition="top center", customdata=roles_txt,
                              marker=dict(size=12, color=cols, symbol=syms, line=dict(color="white", width=1.5)),
                              name="robots", hovertemplate="robot %{text}: %{customdata}<extra></extra>"))
        # time cursors
        out.append(go.Scatter(x=[t[f], t[f]], y=[0, max(cap + 1.5, 5)], mode="lines", line=dict(color="black", width=1),
                              showlegend=False, hoverinfo="skip"))
        out.append(go.Scatter(x=[t[f], t[f]], y=[0, 2.0], mode="lines", line=dict(color="black", width=1),
                              showlegend=False, hoverinfo="skip"))
        # heatmap visibility
        for hk, hid in enumerate(heat_ids):
            out.append(go.Heatmap(visible=(hk == k)))
        return out

    first = dyn(idx[0])
    n_arena = len(first) - 2 - len(heat_ids)
    for tr in first[:n_arena]:
        fig.add_trace(tr, row=1, col=1)
    fig.add_trace(first[n_arena], row=1, col=2)
    fig.add_trace(first[n_arena + 1], row=2, col=2)
    dyn_ids = list(range(n_static, n_static + n_arena + 2)) + heat_ids

    frames = []
    for f in idx:
        k = int(E[f])
        frames.append(go.Frame(data=dyn(f), traces=dyn_ids, name=f"{t[f]:.1f}",
                               layout=dict(title_text=f"Switching fumes — release {k + 1}/{len(schedule)}  "
                                                      f"(t = {t[f]:.1f} s)")))
    fig.frames = frames

    fig.update_xaxes(range=[arena.x_min, arena.x_max], title="x (m)", row=1, col=1, constrain="domain")
    fig.update_yaxes(range=[arena.y_min, arena.y_max], title="y (m)", row=1, col=1, scaleanchor="x", scaleratio=1)
    fig.update_yaxes(range=[-0.2, max(cap + 1.5, 5)], row=1, col=2)
    fig.update_yaxes(range=[0, 2.0], row=2, col=2)
    fig.update_xaxes(title="t (s)", row=2, col=2)
    fig.update_layout(
        title=f"Switching fumes — release 1/{len(schedule)}  (t = 0.0 s)",
        height=660, width=1380, template="plotly_white",
        legend=dict(orientation="h", y=1.085, x=0.17, xanchor="left", yanchor="middle"),
        updatemenus=[dict(type="buttons", x=0.0, y=1.09, xanchor="left", direction="left",
                          buttons=[
                              dict(label="▶ Play", method="animate",
                                   args=[None, dict(frame=dict(duration=80, redraw=True), fromcurrent=True,
                                                    transition=dict(duration=0))]),
                              dict(label="❚❚ Pause", method="animate",
                                   args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, x=0.0, len=0.62, y=-0.02,
                      currentvalue=dict(prefix="t = ", suffix=" s"),
                      steps=[dict(method="animate", label=fr.name,
                                  args=[[fr.name], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                        transition=dict(duration=0))]) for fr in frames])],
    )
    return fig


def save_mission_figures(log: Dict[str, np.ndarray], domain, schedule: PlumeSchedule,
                         cfg: MissionConfig, out_dir: str) -> List[str]:
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, P, R, E = log["t"], log["positions"], log["roles"], log["event"]
    ext = [cfg.arena.x_min, cfg.arena.x_max, cfg.arena.y_min, cfg.arena.y_max]
    paths = []
    n_ev = len(schedule)
    fig, axs = plt.subplots(1, n_ev, figsize=(5.2 * n_ev, 3.9))
    axs = np.atleast_1d(axs)
    th = np.linspace(0, 2 * np.pi, 80)
    for k, ax in enumerate(axs):
        ev = schedule.events[k]
        fld = GaussianPlumeField(ev.field.means, ev.field.variances, ev.field.weights, floor=cfg.tasks.survey_floor)
        ax.imshow(fld(domain.points).reshape(domain.shape), origin="lower", extent=ext, cmap="YlOrRd")
        sel = np.flatnonzero(E == k)
        for i in range(P.shape[1]):
            role = int(R[sel[-1], i])
            ax.plot(P[sel, i, 0], P[sel, i, 1], "-", color=role_color(role), lw=1.2, alpha=0.8)
            ax.plot(P[sel[0], i, 0], P[sel[0], i, 1], "o", mfc="none", mec=role_color(role), ms=6)
            ax.plot(P[sel[-1], i, 0], P[sel[-1], i, 1], "o" if role >= 0 else "s",
                    color=role_color(role), ms=8, mec="w")
        for m in range(ev.field.n_plumes):
            rad = cfg.tasks.near_plume_sigmas * np.sqrt(ev.field.variances[m])
            mu = ev.field.means[m]
            ax.plot(mu[0] + rad * np.cos(th), mu[1] + rad * np.sin(th), ":", color=role_color(m))
        ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_aspect("equal")
        ax.set_title(f"Release {k + 1}: t = {ev.t_start:.0f}–{ev.t_end:.0f} s")
        ax.set_xlabel("x (m)")
    axs[0].set_ylabel("y (m)")
    fig.suptitle("Trajectories per release (○ start, ● tracker end, ■ surveyor end; dotted = 2σ no-entry zone)",
                 fontsize=10)
    fig.tight_layout()
    p = os.path.join(out_dir, "mission_trajectories.png"); fig.savefig(p, dpi=150); paths.append(p)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
    near = log["near_count"]
    for m in range(near.shape[1]):
        axs[0].step(t, near[:, m], where="post", color=PLUME_COLORS[m], label=f"fume {m + 1}")
    axs[0].axhline(cfg.tasks.robots_per_plume, color="k", ls="--", lw=1, label="cap")
    axs[0].set_title(f"Robots within {cfg.tasks.near_plume_sigmas:g}σ of each fume"); axs[0].legend(fontsize=8)
    err = log["tracker_error"]
    for i in range(P.shape[1]):
        for m in range(near.shape[1]):
            y = np.where(R[:, i] == m, err[:, i], np.nan)
            axs[1].plot(t, y, color=PLUME_COLORS[m], lw=0.8, alpha=0.8)
    axs[1].set_title("Tracker distance to assigned fume centre (m)")
    axs[2].plot(t, log["min_distance"]); axs[2].axhline(cfg.safety.safety_distance, color="r", ls="--", lw=1)
    axs[2].set_title("Min inter-robot distance (m)")
    for a in axs:
        for tr in schedule.release_times[1:]:
            a.axvline(tr, color="gray", ls=":", lw=1)
        a.set_xlabel("t (s)"); a.grid(alpha=0.3)
    fig.tight_layout()
    p = os.path.join(out_dir, "mission_metrics.png"); fig.savefig(p, dpi=150); paths.append(p)
    plt.close(fig)
    return paths
