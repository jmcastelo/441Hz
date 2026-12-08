"""Interactive Plotly figures (notebooks, standalone HTML)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.colors import qualitative

from ..analysis.similarity import smooth as smooth_traj
from ..embedding.model import Embedding

PALETTE = qualitative.Plotly + qualitative.D3 + qualitative.Set2


def _fmt_time(t: np.ndarray) -> list[str]:
    return [f"{int(s // 60)}:{s % 60:04.1f}" for s in t]


def trajectories_3d(
    emb: Embedding,
    track_ids: Sequence[int],
    labels: Mapping[int, str] | None = None,
    dims: tuple[int, int, int] = (0, 1, 2),
    smooth: int = 8,
    color_by: str = "track",          # "track" | "time" | "state"
    background: int = 20_000,         # library-wide point cloud size (0 to hide)
    seed: int = 0,
) -> go.Figure:
    """Songs as paths through the shared space."""
    labels = labels or {}
    fig = go.Figure()
    i, j, k = dims

    if background and emb.n_segments:
        rng = np.random.default_rng(seed)
        idx = rng.choice(emb.n_segments, size=min(background, emb.n_segments), replace=False)
        c = emb.coords[idx]
        fig.add_trace(go.Scatter3d(
            x=c[:, i], y=c[:, j], z=c[:, k], mode="markers", name="library",
            marker=dict(size=1.5, color="rgba(150,150,150,0.25)"), hoverinfo="skip",
        ))

    for n, tid in enumerate(track_ids):
        x = smooth_traj(emb.track(tid), smooth)
        t = emb.track_times(tid)
        name = labels.get(int(tid), f"#{tid}")
        hover = [f"{name}<br>{s}" for s in _fmt_time(t)]
        color = PALETTE[n % len(PALETTE)]
        if color_by == "time":
            line = dict(width=4, color=t / max(t[-1], 1e-9), colorscale="Viridis",
                        colorbar=dict(title="position", tickvals=[0, 1], ticktext=["start", "end"])
                        if n == 0 else None)
            mode, marker = "lines", None
        elif color_by == "state":
            line = dict(width=1, color="rgba(80,80,80,0.4)")
            mode = "lines+markers"
            marker = dict(size=3, color=emb.track_states(tid), colorscale="Turbo",
                          cmin=0, cmax=len(emb.state_centers) - 1)
        else:
            line, mode, marker = dict(width=4, color=color), "lines", None
        fig.add_trace(go.Scatter3d(x=x[:, i], y=x[:, j], z=x[:, k], mode=mode, name=name,
                                   line=line, marker=marker, text=hover, hoverinfo="text"))
        # Start (circle) and end (diamond) markers.
        fig.add_trace(go.Scatter3d(
            x=x[[0, -1], i], y=x[[0, -1], j], z=x[[0, -1], k], mode="markers", showlegend=False,
            marker=dict(size=[6, 6], symbol=["circle", "diamond"], color=color), hoverinfo="skip",
        ))

    evr = emb.explained_variance_ratio
    axis = lambda d: dict(title=f"PC{d + 1} ({evr[d]:.0%})" if d < len(evr) else f"PC{d + 1}")
    fig.update_layout(
        scene=dict(xaxis=axis(i), yaxis=axis(j), zaxis=axis(k)),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=30, b=0),
        title=f"Trajectories – view '{emb.view}', smoothing {smooth}",
    )
    return fig


def similarity_heatmap(ssm: np.ndarray, times_x: np.ndarray, times_y: np.ndarray | None = None,
                       title: str = "Self-similarity") -> go.Figure:
    times_y = times_x if times_y is None else times_y
    fig = go.Figure(go.Heatmap(z=ssm, x=times_x, y=times_y, colorscale="Magma", zmin=-1, zmax=1,
                               hovertemplate="x %{x:.1f}s<br>y %{y:.1f}s<br>sim %{z:.2f}<extra></extra>"))
    fig.update_layout(title=title, xaxis_title="time (s)", yaxis_title="time (s)",
                      yaxis=dict(scaleanchor="x", autorange="reversed"), width=650, height=600)
    return fig


def explained_variance(emb: Embedding) -> go.Figure:
    evr = emb.explained_variance_ratio
    fig = go.Figure([
        go.Bar(x=[f"PC{i + 1}" for i in range(len(evr))], y=evr, name="per component"),
        go.Scatter(x=[f"PC{i + 1}" for i in range(len(evr))], y=np.cumsum(evr), name="cumulative"),
    ])
    fig.update_layout(title=f"Explained variance – view '{emb.view}'", yaxis_tickformat=".0%")
    return fig
