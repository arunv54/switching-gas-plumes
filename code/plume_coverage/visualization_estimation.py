"""Detailed HTML animation and static figures for the Step 2 estimation mission
(three fume releases of 60 s each; the robots re-estimate the GMM after every switch)."""

from __future__ import annotations

import html as _html
import json
from typing import Dict, List, Sequence, Union
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import EstimationMissionConfig
from .density import GaussianPlumeField
from .estimation_mission import (coverage_history, coverage_radius, estimation_errors, gmm_error, team_estimate,
                                 truth_per_step)
from .voronoi import bounded_voronoi_polygons

FUME_COLORS = ["#1f6fd1", "#d62728", "#2ca02c", "#9467bd"]
SURVEY_COLOR = "#555555"


def role_color(role: int) -> str:
    return SURVEY_COLOR if role < 0 else FUME_COLORS[role % len(FUME_COLORS)]


def _ring(poly):
    c = poly.mean(axis=0)
    o = np.argsort(np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0]))
    return np.vstack([poly[o], poly[o][:1]])


def _team_edges(P, roles, role, arena):
    idx = np.flatnonzero(roles == role)
    xs, ys = [], []
    if len(idx) < 2:
        return xs, ys
    for poly in bounded_voronoi_polygons(P[idx], arena):
        if len(poly) < 3:
            continue
        r = np.round(_ring(poly), 4)
        xs += r[:, 0].tolist() + [None]
        ys += r[:, 1].tolist() + [None]
    return xs, ys


def _circles(centres, radii, n=40):
    th = np.linspace(0, 2 * np.pi, n)
    xs, ys = [], []
    for c, r in zip(centres, radii):
        if np.any(np.isnan(c)) or np.isnan(r):
            continue
        xs += np.round(c[0] + r * np.cos(th), 4).tolist() + [None]
        ys += np.round(c[1] + r * np.sin(th), 4).tolist() + [None]
    return xs, ys


# ---------------------------------------------------------------------------
# Robot glyph: a shaded sphere (disc + highlight) with a small heading arrow on top
# ---------------------------------------------------------------------------

ROBOT_RADIUS = 0.055          # m, drawn to scale (GRITSBot-sized robot)
_TH = np.linspace(0.0, 2.0 * np.pi, 25)


def headings_from_velocity(V: np.ndarray, min_speed: float = 1e-3) -> np.ndarray:
    """Heading (rad) of every robot at every step = direction of its commanded velocity.

    Single-integrator robots have no physical orientation, so the arrow shows the
    direction of travel. While a robot is (almost) stopped it keeps its last heading;
    before it first moves it shows the direction of its first motion.
    V: (T, N, 2) velocities  ->  (T, N) headings.
    """
    T, N, _ = V.shape
    speed = np.linalg.norm(V, axis=2)
    raw = np.arctan2(V[:, :, 1], V[:, :, 0])
    H = np.zeros((T, N))
    for i in range(N):
        moving = np.flatnonzero(speed[:, i] > min_speed)
        last = raw[moving[0], i] if moving.size else 0.0
        for k in range(T):
            if speed[k, i] > min_speed:
                last = raw[k, i]
            H[k, i] = last
    return H


def _disc(cx, cy, r):
    return (np.round(cx + r * np.cos(_TH), 4).tolist() + [None],
            np.round(cy + r * np.sin(_TH), 4).tolist() + [None])


def robot_glyphs(P: np.ndarray, heading: np.ndarray, roles: np.ndarray, K: int, R: float = ROBOT_RADIUS):
    """Polygon data for the robot bodies (one group per role), highlights and arrows."""
    bodies = {role: ([], []) for role in [*range(K), -1]}
    hx, hy, sx, sy, ax, ay = [], [], [], [], [], []
    for i in range(P.shape[0]):
        x, y, th = P[i, 0], P[i, 1], heading[i]
        bx, by = _disc(x, y, R)
        grp = bodies[int(roles[i])] if int(roles[i]) in bodies else bodies[-1]
        grp[0].extend(bx); grp[1].extend(by)
        # specular highlight (upper-left) -> reads as a sphere
        ex, ey = _disc(x - 0.33 * R, y + 0.33 * R, 0.38 * R)
        hx.extend(ex); hy.extend(ey)
        # small heading arrow: shaft from the centre, head poking just past the rim
        c, s_ = np.cos(th), np.sin(th)
        tip = 1.75 * R
        base = 0.95 * R
        half = 0.42 * R
        sx += [round(x - 0.35 * R * c, 4), round(x + base * c, 4), None]
        sy += [round(y - 0.35 * R * s_, 4), round(y + base * s_, 4), None]
        tx, ty = x + tip * c, y + tip * s_
        lx, ly = x + base * c - half * s_, y + base * s_ + half * c
        rx, ry = x + base * c + half * s_, y + base * s_ - half * c
        ax += [round(v, 4) for v in (tx, lx, rx, tx)] + [None]
        ay += [round(v, 4) for v in (ty, ly, ry, ty)] + [None]
    return bodies, (hx, hy), (sx, sy), (ax, ay)


Truths = Union[GaussianPlumeField, Sequence[GaussianPlumeField]]
COV_GREEN, COV_RED = "#43a047", "#e53935"     # coverage view: not yet sensed / sensed since release
COV_ROBOT_PX = 20                              # robot marker in the coverage view (~0.11 m at default zoom)


def _as_list(truths: Truths) -> List[GaussianPlumeField]:
    return list(truths) if isinstance(truths, (list, tuple)) else [truths]


def _release_index(log, n_rel: int) -> np.ndarray:
    if "event" in log and n_rel > 1:
        return np.asarray(log["event"], dtype=int)
    return np.zeros(len(log["t"]), dtype=int)


def _cell_runs(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> tuple:
    """Covered cells as filled rectangles, one per horizontal run of covered cells in a row
    (a closed polygon per run, separated by None), so the view animates like any scatter trace."""
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    px, py = [], []
    for j in range(mask.shape[0]):
        row = np.concatenate([[False], mask[j], [False]])
        d = np.diff(row.astype(np.int8))
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1):
            x0, x1 = round(xs[a] - dx / 2, 3), round(xs[b] + dx / 2, 3)
            y0, y1 = round(ys[j] - dy / 2, 3), round(ys[j] + dy / 2, 3)
            px += [x0, x1, x1, x0, x0, None]
            py += [y0, y0, y1, y1, y0, None]
    return px, py


def _field_png(Z: np.ndarray, zmax: float) -> str:
    """Fume field (rows = y from y_min up) as a YlOrRd PNG data URI, top row = y_max."""
    import base64
    import io
    from matplotlib import colormaps
    from PIL import Image
    rgba = (colormaps["YlOrRd"](np.clip(Z / zmax, 0, 1)) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(np.flipud(rgba), "RGBA").save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _grid_lines(xs: np.ndarray, ys: np.ndarray) -> tuple:
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    xe = np.round(np.concatenate([xs - dx / 2, [xs[-1] + dx / 2]]), 4)
    ye = np.round(np.concatenate([ys - dy / 2, [ys[-1] + dy / 2]]), 4)
    gx, gy = [], []
    for x in xe:
        gx += [x, x, None]; gy += [ye[0], ye[-1], None]
    for y in ye:
        gx += [xe[0], xe[-1], None]; gy += [y, y, None]
    return gx, gy


# ---------------------------------------------------------------------------
# Side panel (HTML): live GMM actual vs estimate + per-release results table
# ---------------------------------------------------------------------------

_SUB = {1: "&#8321;", 2: "&#8322;", 3: "&#8323;", 4: "&#8324;"}


def _num(v, fmt):
    return "&mdash;" if v is None or not np.isfinite(v) else format(v, fmt).replace("-", "&minus;")


def _gmm_terms(theta: np.ndarray, K: int) -> str:
    """'mu1 = (x, y), s1^2 = v; mu2 = ...' as HTML (blank for unknown fumes)."""
    parts = []
    for m in range(K):
        x, y, v = theta[3 * m:3 * m + 3]
        sub = _SUB.get(m + 1, str(m + 1))
        if np.isfinite(v):
            parts.append(f"&mu;{sub}=({_num(x, '.3f')}, {_num(y, '.3f')}), &sigma;{sub}&sup2;={_num(v, '.4f')}")
        else:
            parts.append(f"fume {m + 1}: not detected")
    return "<br>".join(parts)


def _gmm_equation(theta: np.ndarray, K: int, floor: float, weight: float) -> str:
    terms = []
    for m in range(K):
        x, y, v = theta[3 * m:3 * m + 3]
        w = "" if weight == 1 else f"{weight:g}&middot;"
        if np.isfinite(v):
            terms.append(f"{w}exp(&minus;&#8214;q&minus;({_num(x, '.3f')}, {_num(y, '.3f')})&#8214;&sup2;"
                         f"&thinsp;/&thinsp;(2&middot;{_num(v, '.4f')}))")
        else:
            terms.append(f"<span class='na'>[fume {m + 1} not detected]</span>")
    return f"&phi;(q) = {floor:g} + " + " + ".join(terms)


class ReleaseBook:
    """Everything the side panel needs, computed once from the full-resolution log."""

    def __init__(self, log, truths: List[GaussianPlumeField], cfg: EstimationMissionConfig):
        self.t = log["t"]
        self.truths = truths
        self.K = truths[0].n_plumes
        self.N = log["positions"].shape[1]
        self.floor, self.weight = truths[0].floor, float(truths[0].weights[0])
        self.thr = cfg.gmm_error_threshold
        self.src = getattr(cfg, "gmm_estimate_source", "trackers")
        self.period = cfg.truth.period
        self.ev = _release_index(log, len(truths))
        self.th_hat, self.th, self.err = gmm_error(log, truths, self.src)
        _, _, self.err_all = gmm_error(log, truths, "all")
        self.CF, self.R = log["confirmed"], log["roles_true"]
        self.cov_frac = None          # set by build_estimation_animation (fraction of arena sensed)
        self.roles = getattr(cfg, "allocation_mode", "auto") != "none"
        self.start, self.end, self.cross = [], [], []
        for e in range(len(truths)):
            sel = np.flatnonzero(self.ev == e)
            if sel.size == 0:
                self.start.append(None); self.end.append(None); self.cross.append(None)
                continue
            self.start.append(int(sel[0])); self.end.append(int(sel[-1]))
            below = sel[np.nan_to_num(self.err[sel], nan=np.inf) < self.thr]
            self.cross.append(int(below[0]) if below.size else None)

    def window(self, e: int) -> str:
        t0 = e * self.period
        t1 = (e + 1) * self.period if e < len(self.truths) - 1 else self.t[-1]
        return f"{t0:.0f}&ndash;{t1:.0f} s"

    def panel(self, f: int) -> str:
        K, N, t, e = self.K, self.N, self.t, int(self.ev[f])
        k0 = self.start[e]
        th, thh, err = self.th[f], self.th_hat[f], self.err[f]
        src_txt = ("average of each fume's tracker team" if self.src == "trackers"
                   else "average over all robots that know the fume")
        h = [f"<div class='hdr'>t = {t[f]:6.1f} s &nbsp;&middot;&nbsp; release {e + 1} of {len(self.truths)}"
             f" &nbsp;&middot;&nbsp; {t[f] - t[k0]:5.1f} s since release"]
        if self.cov_frac is not None:
            h.append(f"<br>arena sensed since release (coverage view): {100 * self.cov_frac[f]:5.1f} %")
        h.append("</div>")
        # ---- live GMM ----
        h.append(f"<div class='sec'>Live GMM &mdash; release {e + 1}</div>")
        h.append(f"<div class='eq'><span class='lab act'>Actual</span>{_gmm_equation(th, K, self.floor, self.weight)}</div>")
        h.append(f"<div class='eq'><span class='lab est'>Estimated</span>"
                 f"{_gmm_equation(thh, K, self.floor, self.weight)}</div>")
        names = []
        for m in range(K):
            sub = _SUB.get(m + 1, str(m + 1))
            names += [f"&mu;{sub} x (m)", f"&mu;{sub} y (m)", f"&sigma;{sub}&sup2; (m&sup2;)"]
        rows = []
        for j, nm in enumerate(names):
            fmt = ".4f" if j % 3 == 2 else ".3f"
            d = abs(thh[j] - th[j]) if np.isfinite(thh[j]) else np.nan
            rows.append(f"<tr><td>{nm}</td><td>{_num(th[j], fmt)}</td><td>{_num(thh[j], fmt)}</td>"
                        f"<td>{_num(d, '.4f')}</td></tr>")
        if np.isfinite(err):
            ok = err < self.thr
            badge = (f"<span class='{'ok' if ok else 'bad'}'>{'&#10003;' if ok else '&#10007;'} "
                     f"{'&lt;' if ok else '&ge;'} 10<sup>&minus;2</sup></span>")
        else:
            badge = "<span class='bad'>a fume is not detected yet</span>"
        rows.append(f"<tr class='tot'><td>&#8214;&theta;&#770; &minus; &theta;&#8214;&#8322;</td>"
                    f"<td colspan='2'>{_num(err, '.4f')}</td><td>{badge}</td></tr>")
        rows.append(f"<tr class='small'><td colspan='2'>all-robot average &#8214;&theta;&#770; &minus; &theta;&#8214;&#8322;</td>"
                    f"<td colspan='2'>{_num(self.err_all[f], '.4f')}</td></tr>")
        h.append("<table class='live'><tr><th>parameter</th><th>actual</th><th>estimate</th><th>|error|</th></tr>"
                 + "".join(rows) + "</table>")
        kn = " &nbsp; ".join(f"F{m + 1}: known by {int(self.CF[f, :, m].sum())}/{N}"
                             + (f", trackers {int((self.R[f] == m).sum())}" if self.roles else "")
                             for m in range(K))
        h.append(f"<div class='note'>{kn}<br>estimate = {src_txt}</div>")
        # ---- per-release table ----
        h.append("<div class='sec'>Per-release results (&#8214;&theta;&#770; &minus; &theta;&#8214;&#8322; &lt; 10<sup>&minus;2</sup>)</div>")
        tr = ["<tr><th>release</th><th>actual GMM</th><th>estimated GMM<br><span class='th2'>(end of minute)</span></th>"
              "<th>time to<br>&#8214;err&#8214;&lt;10<sup>&minus;2</sup></th><th>final<br>&#8214;err&#8214;</th></tr>"]
        for r in range(len(self.truths)):
            s0, s1, c = self.start[r], self.end[r], self.cross[r]
            lab = f"<b>{r + 1}</b><br><span class='th2'>{self.window(r)}</span>"
            if s0 is None or f < s0:
                tr.append(f"<tr class='future'><td>{lab}</td><td colspan='4'>not released yet</td></tr>")
                continue
            done = f >= s1
            k = s1 if done else f
            if c is not None and c <= f:
                tt = f"<span class='ok'>{t[c] - t[s0]:.1f} s</span>"
            elif done:
                tt = "<span class='bad'>not reached</span>"
            else:
                tt = f"<span class='pend'>not yet<br>(+{t[f] - t[s0]:.0f} s)</span>"
            ee = self.err[k]
            cls = "cur" if not done else "past"
            live = "" if done else "<br><span class='th2'>(live)</span>"
            tr.append(f"<tr class='{cls}'><td>{lab}</td><td>{_gmm_terms(self.th[k], K)}</td>"
                      f"<td>{_gmm_terms(self.th_hat[k], K)}{live}</td><td>{tt}</td>"
                      f"<td>{_num(ee, '.4f')}{live}</td></tr>")
        h.append("<table class='rel'><colgroup><col style='width:12%'><col style='width:31%'>"
                 "<col style='width:31%'><col style='width:14%'><col style='width:12%'></colgroup>"
                 + "".join(tr) + "</table>")
        return "".join(h)


# ---------------------------------------------------------------------------
# Animation
# ---------------------------------------------------------------------------

def build_estimation_animation(log: Dict[str, np.ndarray], domain, truths: Truths,
                               cfg: EstimationMissionConfig, frames_per_second: float = 3.0):
    """Interactive animation of the mission and the side-panel HTML of every frame.

    Arena: true fume field of the active release (reference only), true (dashed) and estimated
    (solid, team estimate) 2-sigma rings, each team's Voronoi cells, green sensing / communication
    circles, links between robots in range, robots drawn as shaded spheres with a heading arrow
    (colour = role), surveyor targets. Hover a robot for its role, position, speed, heading,
    reading, neighbours and estimate. Side plots with a time cursor: GMM norm error, robots
    within 2-sigma of each fume vs the cap, robots that know each fume, coverage cost H(t).
    Coverage view (second arena, below, same slider): grid cells (``cfg.coverage_cell``) turn from
    green to red once any robot's sensing range has covered them since the release; the field
    turns fully green again at every release.
    Returns (figure, {frame name: panel html}, {frame name: {"r": release index, "t": title}}).
    """
    from . import metrics
    truths = _as_list(truths)
    n_rel = len(truths)
    t, P, R = log["t"], log["positions"], log["roles_true"]
    EM, EV, CF = log["est_means"], log["est_vars"], log["confirmed"]
    near, nbrs = log["near_count"], log["n_neighbors"]
    V = log["velocities"] if "velocities" in log else np.gradient(P, axis=0) / max(cfg.dt, 1e-9)
    TG = log["targets"] if "targets" in log else np.full_like(P, np.nan)
    T, N, _ = P.shape
    K = truths[0].n_plumes
    arena = cfg.arena
    cap = cfg.tasks.robots_per_plume
    roles = getattr(cfg, "allocation_mode", "auto") != "none"   # easy version: no trackers, no cap
    ns = cfg.tasks.near_plume_sigmas
    sense_r = cfg.controller.comm_radius or cfg.safety.sensing_radius
    HD = headings_from_velocity(V)
    ev = _release_index(log, n_rel)
    book = ReleaseBook(log, truths, cfg)
    mu_hat, var_hat = team_estimate(log, book.src)
    TM, TV = truth_per_step(log, truths)
    n_fr = int(round(t[-1] * frames_per_second)) + 1
    idx = np.unique(np.searchsorted(t, np.linspace(0, t[-1], n_fr)).clip(0, T - 1))
    # make sure the last step of every release is a frame (its end-of-minute estimate)
    # ... and the first step of every release (the coverage view shows the fully green field)
    ends = [book.end[e] for e in range(n_rel) if book.end[e] is not None]
    starts = [book.start[e] for e in range(n_rel) if book.start[e] is not None]
    idx = np.unique(np.concatenate([idx, ends, starts])).astype(int)
    cxs, cys, cov_frac, cov_maps = coverage_history(log, cfg, keep_steps=idx)
    book.cov_frac = cov_frac

    phis = [GaussianPlumeField(tr.means, tr.variances, tr.weights, floor=tr.floor)(domain.points) for tr in truths]
    H_t = np.array([metrics.coverage_cost(P[f], domain.points, phis[ev[f]], domain.cell_area) for f in idx])
    zmax = float(max(p.max() for p in phis))
    t_rel = [t[book.start[e]] for e in range(1, n_rel) if book.start[e] is not None]

    # left: arena (rows 1-4) and coverage view (rows 5-8); right: four time plots (2 rows each)
    S = {1: 1, 2: 3, 3: 5, 4: 7}           # side-plot number -> subplot row
    fig = make_subplots(
        rows=8, cols=2, column_widths=[0.6, 0.4],
        specs=[[{"rowspan": 4}, {"rowspan": 2}], [None, None], [None, {"rowspan": 2}], [None, None],
               [{"rowspan": 4}, {"rowspan": 2}], [None, None], [None, {"rowspan": 2}], [None, None]],
        subplot_titles=("Arena — true fume field of the active release (reference only)",
                        ("GMM norm error ‖θ̂ − θ‖₂ — solid: trackers' estimate, dotted: all-robot average"
                         if book.src == "trackers" else "GMM norm error ‖θ̂ − θ‖₂ — all-robot average estimate"),
                        (f"Robots within {ns:g}σ of each fume (cap = {cap}) — blue F1, red F2" if roles else
                         f"Robots within {ns:g}σ of each fume (no cap in this version) — blue F1, red F2"),
                        f"Coverage view — {cfg.coverage_cell:g} m cells turn red once within "
                        f"{coverage_radius(cfg):g} m of any robot (reset every release)",
                        "Robots that know each fume (dashed: mean neighbours)",
                        "Coverage cost H(t) of the active true field"),
        horizontal_spacing=0.075, vertical_spacing=0.045)

    # ---------------- static traces ----------------
    # True fume field of each release as a background IMAGE (layout image), not a heatmap trace:
    # during playback Plotly redraws only the animated scatter traces and clears every other trace
    # type, so a heatmap would vanish while playing. The page script shows the active release's image.
    ax_arena = fig.get_subplot(1, 1)
    xref = ax_arena.xaxis.plotly_name.replace("axis", "")
    yref = ax_arena.yaxis.plotly_name.replace("axis", "")
    for e, phi in enumerate(phis):
        fig.add_layout_image(source=_field_png(phi.reshape(domain.shape), zmax), xref=xref, yref=yref,
                             x=arena.x_min, y=arena.y_max, sizex=arena.x_max - arena.x_min,
                             sizey=arena.y_max - arena.y_min, xanchor="left", yanchor="top",
                             sizing="stretch", opacity=0.7, layer="below", visible=(e == 0))
    # colour bar of the field (a static scatter trace carries it, so it stays during playback)
    fig.add_trace(go.Scatter(x=[None, None], y=[None, None], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(color=[0.0, zmax], cmin=0, cmax=zmax, colorscale="YlOrRd", opacity=0.7,
                                         showscale=True,
                                         colorbar=dict(title="true φ", x=0.555, y=1.0, yanchor="top", len=0.45,
                                                       thickness=11))),
                  row=1, col=1)
    err_lo = 1e-4
    with np.errstate(all="ignore"):
        e_plot = np.clip(book.err, err_lo, None)
        ea_plot = np.clip(book.err_all, err_lo, None)
    fig.add_trace(go.Scatter(x=t, y=e_plot, mode="lines", line=dict(color="#111", width=1.8),
                             name="‖θ̂−θ‖ trackers", showlegend=False,
                             hovertemplate="t=%{x:.1f} s<br>‖θ̂−θ‖=%{y:.4f}<extra>trackers</extra>"), row=S[1], col=2)
    fig.add_trace(go.Scatter(x=t, y=ea_plot, mode="lines", line=dict(color="#888", width=1.2, dash="dot"),
                             name="‖θ̂−θ‖ all robots", showlegend=False,
                             hovertemplate="t=%{x:.1f} s<br>‖θ̂−θ‖=%{y:.4f}<extra>all robots</extra>"), row=S[1], col=2)
    fig.add_trace(go.Scatter(x=[0, t[-1]], y=[book.thr, book.thr], mode="lines",
                             line=dict(color="#2ca02c", dash="dash", width=1.4), showlegend=False,
                             hovertemplate=f"threshold {book.thr:g}<extra></extra>"), row=S[1], col=2)
    cx = [t[c] for c in book.cross if c is not None]
    cy = [max(book.err[c], err_lo) for c in book.cross if c is not None]
    fig.add_trace(go.Scatter(x=cx, y=cy, mode="markers", marker=dict(color="#2ca02c", size=9, symbol="star",
                                                                     line=dict(color="#111", width=0.8)),
                             showlegend=False, hovertemplate="first ‖θ̂−θ‖ < 10⁻² at t=%{x:.1f} s<extra></extra>"),
                  row=S[1], col=2)
    for m in range(K):
        c = FUME_COLORS[m]
        fig.add_trace(go.Scatter(x=t, y=near[:, m], mode="lines", line=dict(color=c, width=1.6, shape="hv"),
                                 showlegend=False, name=f"fume {m + 1}"), row=S[2], col=2)
        fig.add_trace(go.Scatter(x=t, y=CF[:, :, m].sum(axis=1), mode="lines",
                                 line=dict(color=c, width=1.6, shape="hv"),
                                 showlegend=False, name=f"fume {m + 1}"), row=S[3], col=2)
    fig.add_trace(go.Scatter(x=[0, t[-1]] if roles else [None], y=[cap, cap] if roles else [None], mode="lines",
                             line=dict(color="black", dash="dash"),
                             showlegend=False, hoverinfo="skip"), row=S[2], col=2)
    fig.add_trace(go.Scatter(x=t, y=nbrs.mean(axis=1), mode="lines", line=dict(color="gray", dash="dash", width=1),
                             showlegend=False, name="mean neighbours"), row=S[3], col=2)
    fig.add_trace(go.Scatter(x=t[idx], y=H_t, mode="lines", line=dict(color="#333", width=1.6),
                             showlegend=False, name="H(t)"), row=S[4], col=2)
    # coverage view background: every cell green (the red cells are drawn on top, per frame)
    fig.add_trace(go.Scatter(x=[arena.x_min, arena.x_max, arena.x_max, arena.x_min, arena.x_min],
                             y=[arena.y_min, arena.y_min, arena.y_max, arena.y_max, arena.y_min],
                             mode="lines", fill="toself", fillcolor=COV_GREEN, line=dict(width=0),
                             showlegend=False, hoverinfo="skip"), row=5, col=1)
    # legend keys for the coverage view
    for nm, colr in [("cell not yet sensed", COV_GREEN), ("cell sensed since release", COV_RED)]:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=nm, showlegend=True,
                                 marker=dict(symbol="square", size=11, color=colr, line=dict(color="#555", width=0.5))),
                      row=5, col=1)
    n_static = len(fig.data)
    for row in (1, 5):
        fig.add_shape(type="rect", x0=arena.x_min, y0=arena.y_min, x1=arena.x_max, y1=arena.y_max,
                      line=dict(color="black", width=2), row=row, col=1)
    for sp in range(1, 5):                  # release switches
        for tr_ in t_rel:
            fig.add_vline(x=tr_, line=dict(color="#9467bd", width=1, dash="dot"), row=S[sp], col=2)

    ymax = {1: 3.0, 2: max(cap + 1.5, 5), 3: N + 0.5}
    hmax = float(H_t.max()) * 1.05 if len(H_t) else 1.0

    # ---------------- dynamic traces ----------------
    def dyn(f: int) -> List:
        out = []
        Pf, e = P[f], int(ev[f])
        # true (dashed) and estimated (solid, team estimate) 2-sigma rings
        tx, ty = _circles(TM[f], ns * np.sqrt(TV[f]), 72)
        out.append(go.Scatter(x=tx, y=ty, mode="lines", line=dict(color="black", dash="dash", width=1.4),
                              name=f"true fume {ns:g}σ", showlegend=True, hoverinfo="skip"))
        for m in range(K):
            ex_, ey_ = _circles(mu_hat[f, m:m + 1], ns * np.sqrt(var_hat[f, m:m + 1]), 72)
            out.append(go.Scatter(x=ex_, y=ey_, mode="lines", line=dict(color=FUME_COLORS[m], width=2.2),
                                  name=f"estimated F{m + 1} {ns:g}σ", showlegend=True, hoverinfo="skip"))
        # green sensing / communication circles and links between robots in range
        sx_, sy_ = _circles(Pf, [sense_r] * N, 36)
        out.append(go.Scatter(x=sx_, y=sy_, mode="lines", line=dict(color="#2ca02c", width=1), opacity=0.7,
                              name=(f"sensing range {sense_r:g} m" if abs(coverage_radius(cfg) - sense_r) < 1e-9
                                    else f"communication range {sense_r:g} m"), showlegend=True, hoverinfo="skip"))
        ex, ey = [], []
        D = np.linalg.norm(Pf[:, None] - Pf[None], axis=2)
        for i in range(N):
            for j in range(i + 1, N):
                if D[i, j] <= sense_r:
                    ex += [round(Pf[i, 0], 3), round(Pf[j, 0], 3), None]
                    ey += [round(Pf[i, 1], 3), round(Pf[j, 1], 3), None]
        out.append(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#666", width=1.2),
                              name="in communication", showlegend=True, hoverinfo="skip"))
        # team Voronoi cells (fume teams + surveyors)
        for role in [*range(K), -1]:
            vx, vy = _team_edges(Pf, R[f], role, arena)
            out.append(go.Scatter(x=vx, y=vy, mode="lines", line=dict(color=role_color(role), width=1, dash="dot"),
                                  opacity=0.6, name=("team Voronoi cells" if roles else "Voronoi cells") if role == -1 else None,
                                  showlegend=(role == -1), hoverinfo="skip"))
        # surveyor exploration targets
        tg = TG[f]
        out.append(go.Scatter(x=np.round(tg[:, 0], 3), y=np.round(tg[:, 1], 3), mode="markers",
                              marker=dict(symbol="x-thin", size=9, line=dict(color=SURVEY_COLOR, width=2)),
                              name="surveyor target" if roles else "frontier target",
                              showlegend=roles or getattr(cfg.estimator, "motion", "lloyd") == "lloyd_frontier",
                              hoverinfo="skip"))
        # robots: shaded spheres + heading arrows
        bodies, (hx, hy), (shx, shy), (ahx, ahy) = robot_glyphs(Pf, HD[f], R[f], K)
        for role in [*range(K), -1]:
            bx, by = bodies[role]
            label = ("surveyor" if roles else "robot (Lloyd)") if role < 0 else f"tracker fume {role + 1}"
            out.append(go.Scatter(x=bx, y=by, mode="lines", fill="toself", fillcolor=role_color(role),
                                  line=dict(color="#222", width=1), name=label,
                                  showlegend=(roles or role < 0), hoverinfo="skip"))
        out.append(go.Scatter(x=hx, y=hy, mode="lines", fill="toself", fillcolor="rgba(255,255,255,0.55)",
                              line=dict(width=0), showlegend=False, hoverinfo="skip"))
        out.append(go.Scatter(x=shx, y=shy, mode="lines", line=dict(color="#111", width=2.2),
                              showlegend=False, hoverinfo="skip"))
        out.append(go.Scatter(x=ahx, y=ahy, mode="lines", fill="toself", fillcolor="#111",
                              line=dict(color="#111", width=1), name="heading (direction of travel)",
                              showlegend=True, hoverinfo="skip"))
        # hover layer + ids
        info = []
        for i in range(N):
            role = ("surveyor" if roles else "Lloyd (no roles)") if R[f, i] < 0 else f"tracker of fume {R[f, i] + 1}"
            spd = float(np.linalg.norm(V[f, i]))
            parts = [f"<b>robot {i}</b> — {role}",
                     f"position ({Pf[i, 0]:+.2f}, {Pf[i, 1]:+.2f}) m",
                     f"speed {spd:.3f} m/s, heading {np.degrees(HD[f, i]):+.0f}°",
                     f"reading z = {log['readings'][f, i]:.3f}",
                     f"neighbours in range: {int(nbrs[f, i])}"]
            for m in range(K):
                if CF[f, i, m]:
                    parts.append(f"fume {m + 1}: μ̂=({EM[f, i, m, 0]:+.3f}, {EM[f, i, m, 1]:+.3f}), "
                                 f"σ̂²={EV[f, i, m]:.4f}")
                else:
                    parts.append(f"fume {m + 1}: not known")
            if not np.isnan(tg[i, 0]):
                parts.append(f"exploring towards ({tg[i, 0]:+.2f}, {tg[i, 1]:+.2f})")
            info.append("<br>".join(parts))
        out.append(go.Scatter(x=np.round(Pf[:, 0], 3), y=np.round(Pf[:, 1], 3), mode="markers+text",
                              text=[str(i) for i in range(N)], textposition="top right",
                              textfont=dict(size=10, color="#111"), customdata=info,
                              marker=dict(size=16, color="rgba(0,0,0,0)"),
                              showlegend=False, hovertemplate="%{customdata}<extra></extra>"))
        # ---- coverage view: sensed cells, robots and their sensing ranges
        rx_, ry_ = _cell_runs(cov_maps[f], cxs, cys)
        cov = [go.Scatter(x=rx_ or [None], y=ry_ or [None], mode="lines", fill="toself", fillcolor=COV_RED,
                          line=dict(width=0), showlegend=False, hoverinfo="skip")]
        short = [f"<b>robot {i}</b> — " + (("surveyor" if roles else "Lloyd (no roles)") if R[f, i] < 0
                                          else f"tracker of fume {R[f, i] + 1}")
                 for i in range(N)]
        cx_, cy_ = _circles(Pf, [coverage_radius(cfg)] * N, 28)
        cov.append(go.Scatter(x=[None if v is None else round(v, 3) for v in cx_],
                              y=[None if v is None else round(v, 3) for v in cy_], mode="lines",
                              line=dict(color="#111", width=1.2), showlegend=False, hoverinfo="skip"))
        # robots as role-coloured discs (marker size ~ robot diameter at the default zoom) with hover info
        cov.append(go.Scatter(x=np.round(Pf[:, 0], 3), y=np.round(Pf[:, 1], 3), mode="markers+text",
                              text=[str(i) for i in range(N)], textposition="top right",
                              textfont=dict(size=9, color="#111"),
                              marker=dict(size=COV_ROBOT_PX, color=[role_color(int(r_)) for r_ in R[f]],
                                          line=dict(color="#111", width=1.2)),
                              showlegend=False, customdata=short,
                              hovertemplate="%{customdata}<br>(full details: hover the robot in the arena above)"
                                            "<extra></extra>"))
        # time cursors in the four side plots
        cur = []
        for sp in range(1, 5):
            top = hmax if sp == 4 else ymax[sp]
            low = err_lo if sp == 1 else 0.0
            cur.append(go.Scatter(x=[t[f], t[f]], y=[low, top], mode="lines", line=dict(color="black", width=1),
                                  showlegend=False, hoverinfo="skip"))
        # Plotly leaves traces with no points out of the legend, and with redraw-free playback the
        # legend is drawn once (first frame): give empty traces a single gap point instead
        for tr_ in out + cov:
            if tr_.x is None or len(tr_.x) == 0:
                tr_.x, tr_.y = [None], [None]
        return out, cov, cur

    a0, c0, k0_ = dyn(idx[0])
    for tr_ in a0:
        fig.add_trace(tr_, row=1, col=1)
    for tr_ in c0:
        fig.add_trace(tr_, row=5, col=1)
    for sp in range(1, 5):
        fig.add_trace(k0_[sp - 1], row=S[sp], col=2)
    dyn_ids = list(range(n_static, n_static + len(a0) + len(c0) + len(k0_)))
    # static cell grid drawn over the coverage cells but under nothing that moves much
    gx_, gy_ = _grid_lines(cxs, cys)
    fig.add_trace(go.Scatter(x=gx_, y=gy_, mode="lines", line=dict(color="rgba(255,255,255,0.55)", width=0.6),
                             showlegend=False, hoverinfo="skip"), row=5, col=1)

    def title(f):
        e = int(ev[f])
        k0 = book.start[e]
        return (f"t = {t[f]:5.1f} s   |   release {e + 1} of {n_rel}  ({t[f] - t[k0]:4.1f} s since release)   |   "
                f"‖θ̂ − θ‖₂ = {_plain(book.err[f])}   |   sensed {100 * cov_frac[f]:5.1f} %")

    # Frames hold only scatter traces, so playback needs no full redraw (a redraw takes ~0.2 s).
    # The page script switches the fume-field image at a release and updates the title and panel.
    frames, panels, info = [], {}, {}
    for f in idx:
        name = f"{t[f]:.2f}"
        a_, c_, k_ = dyn(f)
        frames.append(go.Frame(data=a_ + c_ + k_, traces=dyn_ids, name=name))
        panels[name] = book.panel(f)
        info[name] = {"r": int(ev[f]), "t": title(f)}
    fig.frames = frames

    pad = 0.05
    for row in (1, 5):                       # both arenas: same ranges, equal aspect
        fig.update_xaxes(range=[arena.x_min - pad, arena.x_max + pad], title="x (m)", row=row, col=1,
                         constrain="domain")
    fig.update_yaxes(range=[arena.y_min - pad, arena.y_max + pad], title="y (m)", row=1, col=1,
                     scaleanchor="x", scaleratio=1, constrain="domain")
    cov_x = fig.get_subplot(5, 1).xaxis.plotly_name.replace("axis", "")
    fig.update_yaxes(range=[arena.y_min - pad, arena.y_max + pad], title="y (m)", row=5, col=1,
                     scaleanchor=cov_x, scaleratio=1, constrain="domain")
    fig.update_yaxes(type="log", range=[np.log10(err_lo), np.log10(ymax[1])], row=S[1], col=2,
                     tickvals=[1e-4, 1e-3, 1e-2, 1e-1, 1], ticktext=["10⁻⁴", "10⁻³", "10⁻²", "10⁻¹", "1"])
    fig.update_yaxes(range=[-0.2, ymax[2]], row=S[2], col=2)
    fig.update_yaxes(range=[-0.2, ymax[3]], row=S[3], col=2)
    fig.update_yaxes(range=[0, hmax], row=S[4], col=2)
    for sp in range(1, 5):
        fig.update_xaxes(range=[0, t[-1]], row=S[sp], col=2, title="t (s)" if sp == 4 else None,
                         showticklabels=(sp == 4), dtick=30)
    for a in fig.layout.annotations:     # smaller subplot titles
        a.font = dict(size=11)
    fig.update_layout(
        title=dict(text=title(idx[0]), font=dict(size=13, family="monospace"), y=0.99, yanchor="top"),
        height=1180, width=1130, template="plotly_white", hovermode="closest",
        margin=dict(t=150, l=55, r=20, b=80),
        legend=dict(orientation="h", x=0.0, y=1.04, xanchor="left", yanchor="bottom", font=dict(size=10),
                    itemwidth=30, traceorder="normal"),
        updatemenus=[dict(type="buttons", x=0.0, y=-0.045, yanchor="top", xanchor="left", direction="left",
                          buttons=[
                              dict(label="▶ Play", method="animate",
                                   args=[None, dict(frame=dict(duration=80, redraw=False), fromcurrent=True,
                                                    transition=dict(duration=0))]),
                              dict(label="❚❚ Pause", method="animate",
                                   args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(active=0, x=0.12, len=0.88, y=-0.03, yanchor="top",
                      currentvalue=dict(visible=False),
                      steps=[dict(method="animate", label=fr.name,
                                  args=[[fr.name], dict(mode="immediate", frame=dict(duration=0, redraw=False),
                                                        transition=dict(duration=0))]) for fr in frames])],
    )
    return fig, panels, info


def _plain(v) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v:.4f}"


def make_estimation_animation(log, domain, truths: Truths, cfg: EstimationMissionConfig,
                              frames_per_second: float = 3.0) -> go.Figure:
    """Plotly figure only (without the HTML side panel); see ``write_estimation_html``."""
    return build_estimation_animation(log, domain, truths, cfg, frames_per_second)[0]


_PAGE_CSS = """
body{margin:0;font-family:Segoe UI,Helvetica,Arial,sans-serif;background:#fff;color:#111}
#wrap{display:flex;align-items:flex-start;gap:10px;padding:6px}
#plotcol{flex:0 0 auto}
#side{flex:0 0 470px;width:470px;max-height:calc(100vh - 14px);overflow-y:auto;border:1px solid #ccc;border-radius:8px;
      padding:10px 12px;font-size:12.5px;line-height:1.35;background:#fcfcfc;position:sticky;top:6px}
#side h2{font-size:15px;margin:0 0 6px 0}
.hdr{font-family:Consolas,monospace;font-size:12.5px;background:#eef3fb;border-radius:5px;padding:5px 7px;margin-bottom:6px}
.sec{font-weight:600;font-size:13.5px;margin:10px 0 4px 0;border-bottom:1px solid #ddd;padding-bottom:2px}
.eq{font-family:Cambria,Georgia,serif;font-size:12.5px;margin:3px 0;padding:4px 6px;background:#fff;border:1px solid #e3e3e3;border-radius:4px}
.lab{display:inline-block;font-family:Segoe UI,Arial,sans-serif;font-size:11px;font-weight:600;color:#fff;border-radius:3px;padding:0 5px;margin-right:6px}
.act{background:#333}.est{background:#1f6fd1}.na{color:#999}
table{border-collapse:collapse;width:100%;margin-top:4px}
th,td{border:1px solid #ddd;padding:2px 5px;text-align:center;vertical-align:middle}
th{background:#f0f0f0;font-weight:600;font-size:12px}
table.live td:first-child{text-align:left;font-family:Cambria,Georgia,serif}
table.live td{font-family:Consolas,monospace;font-size:12px}
tr.tot td{background:#f6f6f6;font-weight:600}
tr.small td{font-size:11px;color:#666}
table.rel{table-layout:fixed}
table.rel td{font-size:11px;font-family:Consolas,monospace;padding:2px 3px;word-wrap:break-word}
table.rel th{font-size:11px;padding:2px 3px}
table.rel td:first-child{font-family:Segoe UI,Arial,sans-serif}
tr.future td{color:#aaa;font-style:italic}
tr.cur td{background:#fffbe6}
.th2{font-weight:normal;font-size:10.5px;color:#666}
.ok{color:#1a7f1a;font-weight:600}.bad{color:#c0392b;font-weight:600}.pend{color:#b8860b}
.note{font-size:11px;color:#555;margin-top:4px}
.foot{font-size:10.5px;color:#666;margin-top:8px}
"""

_PAGE_JS = """
(function(){
  var gd = document.getElementById('{plot_id}');
  var names = Object.keys(PANELS), vals = names.map(parseFloat);
  var current = null;
  function show(name){
    if (name === undefined || name === null) return;
    name = String(name);
    if (!(name in PANELS)) {               // nearest frame
      var v = parseFloat(name), best = 0;
      for (var i = 1; i < vals.length; i++) if (Math.abs(vals[i] - v) < Math.abs(vals[best] - v)) best = i;
      name = names[best];
    }
    if (name === current) return;
    current = name;
    var side = document.getElementById('sidebody');
    if (side) side.innerHTML = PANELS[name];
    var fi = FRAMEINFO[name];
    if (!fi) return;
    // title (set the layout value too, so a later redraw keeps it)
    if (gd.layout.title) gd.layout.title.text = fi.t;
    var tt = gd.querySelector('.gtitle');
    if (tt) tt.textContent = fi.t;
    // fume field of the active release: layout images 0 .. N_RELEASES-1
    if (fi.r !== shownRelease) {
      shownRelease = fi.r;
      var upd = {};
      for (var r = 0; r < N_RELEASES; r++) upd['images[' + r + '].visible'] = (r === fi.r);
      setTimeout(function(){ Plotly.relayout(gd, upd); }, 0);
    }
  }
  var shownRelease = 0;
  gd.on('plotly_animatingframe', function(e){ show(e && e.name); });
  gd.on('plotly_sliderchange', function(e){
    if (!e || !e.step) return;
    show(e.step.args && e.step.args[0] ? e.step.args[0][0] : e.step.label);
  });
  function init(){
    var st = gd._fullLayout && gd._fullLayout.sliders && gd._fullLayout.sliders[0];
    show(st ? st.steps[st.active || 0].label : names[0]);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
  window.__showPanel = show;
})();
"""


def write_estimation_html(log, domain, truths: Truths, cfg: EstimationMissionConfig, path: str,
                          frames_per_second: float = 3.0, page_title: str = "Plume mission",
                          include_plotlyjs="inline") -> str:
    """Write the animation plus the synced side panel (live GMM + per-release table) to ``path``.

    ``include_plotlyjs``: "inline" (default) embeds plotly.js so the page works offline;
    "cdn" loads it from the plotly CDN (about 4.6 MB smaller, used for the web/GitHub Pages copies).
    """
    fig, panels, info = build_estimation_animation(log, domain, truths, cfg, frames_per_second)
    data = json.dumps(panels, separators=(",", ":")).replace("</", "<\\/")
    finfo = json.dumps(info, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    plot = fig.to_html(full_html=False, include_plotlyjs=("cdn" if include_plotlyjs == "cdn" else True),
                       auto_play=False, div_id="mission",
                       post_script=_PAGE_JS)
    thr = cfg.gmm_error_threshold
    foot = (f"&theta; = [&mu;&#8321;x, &mu;&#8321;y, &sigma;&#8321;&sup2;, &mu;&#8322;x, &mu;&#8322;y, &sigma;&#8322;&sup2;]; "
            f"weights w = {float(_as_list(truths)[0].weights[0]):g} and floor &epsilon; = {_as_list(truths)[0].floor:g} are known. "
            f"&lsquo;Time to &lt; {thr:g}&rsquo; = first time after the release that &#8214;&theta;&#770; &minus; &theta;&#8214;&#8322; "
            f"&lt; {thr:g}. The robots are told when a release happens, not the new values.")
    page = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{_html.escape(page_title)}</title>
<style>{_PAGE_CSS}</style>
<script>var PANELS = {data};</script>
<script>var FRAMEINFO = {finfo}; var N_RELEASES = {len(_as_list(truths))};</script></head>
<body><div id="wrap"><div id="plotcol">{plot}</div>
<div id="side"><h2>GMM estimate &mdash; actual vs robots</h2><div id="sidebody"></div>
<div class="foot">{foot}</div></div></div></body></html>"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(page)
    return path


# ---------------------------------------------------------------------------
# Static figures
# ---------------------------------------------------------------------------

def save_estimation_figures(log, domain, truths: Truths, cfg: EstimationMissionConfig,
                            out_dir: str) -> List[str]:
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    truths = _as_list(truths)
    n_rel = len(truths)
    t, P, R = log["t"], log["positions"], log["roles_true"]
    K = truths[0].n_plumes
    ns = cfg.tasks.near_plume_sigmas
    ev = _release_index(log, n_rel)
    book = ReleaseBook(log, truths, cfg)
    pos_err, var_err = estimation_errors(log, truths)
    ext = [cfg.arena.x_min, cfg.arena.x_max, cfg.arena.y_min, cfg.arena.y_max]
    th = np.linspace(0, 2 * np.pi, 80)
    t_rel = [t[book.start[e]] for e in range(1, n_rel) if book.start[e] is not None]
    paths = []

    def rel_lines(ax):
        for x in t_rel:
            ax.axvline(x, color="#9467bd", ls=":", lw=1)

    # 1. GMM norm error
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.semilogy(t, book.err, color="k", lw=1.5,
                label="trackers' estimate (used in the table)" if book.src == "trackers"
                else "all-robot average estimate (used in the table)")
    ax.semilogy(t, book.err_all, color="0.55", lw=1, ls=":", label="all-robot average")
    ax.axhline(book.thr, color="#2ca02c", ls="--", lw=1.2, label=f"threshold {book.thr:g}")
    for e, c in enumerate(book.cross):
        if c is not None:
            ax.plot(t[c], book.err[c], "*", color="#2ca02c", ms=13, mec="k")
            ax.annotate(f"R{e + 1}: {t[c] - t[book.start[e]]:.1f} s", (t[c], book.err[c]),
                        textcoords="offset points", xytext=(5, 8), fontsize=9)
    rel_lines(ax)
    ax.set_ylim(1e-4, 3)
    ax.set_xlabel("t (s)"); ax.set_title("GMM norm error ||θ̂ − θ||₂ per release (★ first time below threshold)")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    p = os.path.join(out_dir, "gmm_error.png"); fig.savefig(p, dpi=150); paths.append(p)
    plt.close(fig)

    # 2. estimation convergence (per-robot errors)
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    for m in range(K):
        c = FUME_COLORS[m]
        with np.errstate(all="ignore"):
            axs[0].semilogy(t, np.nanmean(pos_err[:, :, m], axis=1), color=c, label=f"fume {m + 1} mean")
            axs[0].semilogy(t, np.nanmax(pos_err[:, :, m], axis=1), color=c, ls=":", label=f"fume {m + 1} max")
            axs[1].semilogy(t, np.nanmean(var_err[:, :, m], axis=1), color=c, label=f"fume {m + 1}")
            spread = np.nanstd(log["est_means"][:, :, m, :], axis=1).sum(axis=1)
            axs[2].semilogy(t, spread + 1e-6, color=c, label=f"fume {m + 1}")
    axs[0].set_title("Centre error |mu_hat - mu| over robots (m)")
    axs[1].set_title("Relative variance error |s2_hat - s2| / s2")
    axs[2].set_title("Disagreement between robots (std of mu_hat, m)")
    for a in axs:
        rel_lines(a)
        a.set_xlabel("t (s)"); a.grid(alpha=0.3, which="both"); a.legend(fontsize=7)
    fig.tight_layout()
    p = os.path.join(out_dir, "estimation_convergence.png"); fig.savefig(p, dpi=150); paths.append(p)
    plt.close(fig)

    # 3. trajectories + end-of-release estimate, one panel per release
    mu_hat, var_hat = team_estimate(log, book.src)
    fig, axs = plt.subplots(1, n_rel, figsize=(6.4 * n_rel, 4.6), squeeze=False)
    for e, ax in enumerate(axs[0]):
        s0, s1 = book.start[e], book.end[e]
        tr = truths[e]
        ax.imshow(tr(domain.points).reshape(domain.shape), origin="lower", extent=ext, cmap="YlOrRd", alpha=0.8)
        if s0 is None:
            ax.set_title(f"release {e + 1}: not reached"); continue
        for i in range(P.shape[1]):
            role = int(R[s1, i])
            ax.plot(P[s0:s1 + 1, i, 0], P[s0:s1 + 1, i, 1], "-", color=role_color(role), lw=1.0, alpha=0.8)
            ax.plot(P[s0, i, 0], P[s0, i, 1], "o", mfc="none", mec=role_color(role), ms=5)
            ax.plot(P[s1, i, 0], P[s1, i, 1], "o" if role >= 0 else "s", color=role_color(role), ms=7, mec="w")
        for m in range(K):
            r = ns * np.sqrt(tr.variances[m])
            ax.plot(tr.means[m][0] + r * np.cos(th), tr.means[m][1] + r * np.sin(th), "k--", lw=1)
            mu, v = mu_hat[s1, m], var_hat[s1, m]
            if np.isfinite(v):
                re = ns * np.sqrt(v)
                ax.plot(mu[0] + re * np.cos(th), mu[1] + re * np.sin(th), color=FUME_COLORS[m], lw=2)
                ax.plot(*mu, "+", color=FUME_COLORS[m], ms=11, mew=2)
        c = book.cross[e]
        tt = f"{t[c] - t[s0]:.1f} s" if c is not None else "not reached"
        ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_aspect("equal")
        ax.set_title(f"release {e + 1} ({book.window(e).replace('&ndash;', '–')}): ||err|| < {book.thr:g} at {tt}, "
                     f"final {_plain(book.err[s1])}", fontsize=10)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    fig.suptitle("Trajectories per release (○ start, ● tracker, ■ surveyor); dashed = true 2σ, solid = estimated 2σ",
                 fontsize=11)
    fig.tight_layout()
    p = os.path.join(out_dir, "trajectories.png"); fig.savefig(p, dpi=150); paths.append(p)
    plt.close(fig)

    # 4. coverage / safety
    fig, axs = plt.subplots(1, 4, figsize=(19, 3.6))
    for m in range(K):
        axs[0].step(t, log["near_count"][:, m], where="post", color=FUME_COLORS[m], label=f"fume {m + 1}")
        axs[1].step(t, (R == m).sum(axis=1), where="post", color=FUME_COLORS[m], label=f"fume {m + 1}")
    axs[0].axhline(cfg.tasks.robots_per_plume, color="k", ls="--", lw=1, label="cap")
    axs[0].set_title(f"Robots within {ns:g}σ of each true fume")
    axs[1].set_title("Trackers assigned per fume (auction)")
    axs[2].plot(t, log["min_distance"]); axs[2].axhline(cfg.safety.safety_distance, color="r", ls="--", lw=1)
    axs[2].set_title("Min inter-robot distance (m)")
    _, _, cov_frac, _ = coverage_history(log, cfg)
    axs[3].plot(t, 100 * cov_frac, color="#e53935")
    axs[3].set_ylim(0, 102)
    axs[3].set_title(f"Arena sensed since release (%), {cfg.coverage_cell:g} m cells")
    for a in axs:
        rel_lines(a)
        a.set_xlabel("t (s)"); a.grid(alpha=0.3)
    axs[0].legend(fontsize=8); axs[1].legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(out_dir, "coverage_metrics.png"); fig.savefig(p, dpi=150); paths.append(p)
    plt.close(fig)
    return paths
