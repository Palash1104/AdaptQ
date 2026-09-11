"""
3D anatomy view for the AdaptQ demo.

Renders the contoured structures as point clouds at two time points --
the planning CT and the current fraction -- so the migration that
drives the whole problem is directly visible rather than inferred from
a dose number.

Everything here is read-only: it reconstructs 3D coordinates from the
flat voxel index lists the environment already holds, and never
touches the environment.

COORDINATE RECONSTRUCTION
Voxels are stored as flat indices into a 128x128x128 grid:

    x = i // 16384
    y = (i % 16384) // 128
    z = i % 128

Physical position is that multiplied by the voxel dimensions, which
for OpenKBP-Opt are typically 3.906 x 3.906 x 2.5 mm -- in-plane
resolution is coarser than slice spacing.
"""

from pathlib import Path

import numpy as np

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY = True
except ImportError:
    PLOTLY = False


GRID = 128
PLANE = GRID * GRID

DEFAULT_VOXEL_MM = (3.906, 3.906, 2.5)

# Targets are drawn translucent so the organs inside remain visible.
STRUCTURE_STYLE = {
    "PTV70":        {"colour": "#B33A1A", "opacity": 0.22, "size": 2.2,
                     "default_on": True},
    "PTV63":        {"colour": "#D8703F", "opacity": 0.10, "size": 2.0,
                     "default_on": False},
    "PTV56":        {"colour": "#E8A87C", "opacity": 0.08, "size": 2.0,
                     "default_on": False},
    "LeftParotid":  {"colour": "#1F7A7A", "opacity": 0.95, "size": 3.4,
                     "default_on": True},
    "RightParotid": {"colour": "#3FA7A7", "opacity": 0.95, "size": 3.4,
                     "default_on": True},
    "SpinalCord":   {"colour": "#7C5CBF", "opacity": 0.85, "size": 2.6,
                     "default_on": True},
    "Brainstem":    {"colour": "#5A3FA0", "opacity": 0.85, "size": 2.6,
                     "default_on": True},
    "Larynx":       {"colour": "#8A8A8A", "opacity": 0.80, "size": 2.6,
                     "default_on": False},
    "Esophagus":    {"colour": "#A0A0A0", "opacity": 0.80, "size": 2.6,
                     "default_on": False},
    "Mandible":     {"colour": "#C0C0C0", "opacity": 0.55, "size": 2.2,
                     "default_on": False},
}

MAX_POINTS = 900     # per structure, per panel


def read_voxel_dimensions(patient_dir):
    """Physical voxel size in mm, falling back to the dataset default."""

    if patient_dir is None:
        return DEFAULT_VOXEL_MM

    path = Path(patient_dir) / "voxel_dimensions.csv"

    if not path.exists():
        return DEFAULT_VOXEL_MM

    try:
        dims = np.loadtxt(path)
        if dims.size == 3:
            return tuple(float(d) for d in dims)
    except Exception:
        pass

    return DEFAULT_VOXEL_MM


def to_mm(idx, voxel_mm):
    """Flat voxel indices to physical coordinates in millimetres."""

    idx = np.asarray(idx)

    x = (idx // PLANE) * voxel_mm[0]
    y = ((idx % PLANE) // GRID) * voxel_mm[1]
    z = (idx % GRID) * voxel_mm[2]

    return x, y, z


def subsample(idx, max_points=MAX_POINTS, seed=0):
    """
    Thin a structure to a renderable number of points.

    Fixed seed so the cloud does not shimmer between Streamlit reruns,
    which would look like motion that is not there.
    """

    idx = np.asarray(idx)

    if idx.size <= max_points:
        return idx

    rng = np.random.RandomState(seed)

    return np.sort(rng.choice(idx, size=max_points, replace=False))


def centroid_mm(idx, voxel_mm):
    x, y, z = to_mm(idx, voxel_mm)
    return np.array([x.mean(), y.mean(), z.mean()])


def migration_table(base_structures, current_structures, voxel_mm):
    """
    How far each structure has moved and how much volume it has lost.

    This is the quantitative companion to the 3D view: a point cloud
    shows that something moved, this says how much.
    """

    rows = []

    for name in STRUCTURE_STYLE:

        a = base_structures.get(name)
        b = current_structures.get(name)

        if a is None or b is None or a.size == 0 or b.size == 0:
            continue

        shift = float(
            np.linalg.norm(centroid_mm(b, voxel_mm) - centroid_mm(a, voxel_mm))
        )

        volume_change = 100.0 * (b.size - a.size) / a.size

        if shift < 0.5 and abs(volume_change) < 1.0:
            continue

        rows.append(
            {
                "Structure": name,
                "Moved (mm)": round(shift, 2),
                "Volume change": f"{volume_change:+.1f}%",
                "Voxels": f"{a.size:,} to {b.size:,}",
            }
        )

    rows.sort(key=lambda r: -r["Moved (mm)"])

    return rows


def _traces(structures, voxel_mm, scene, show_legend):
    """Build one panel's worth of Scatter3d traces."""

    traces = []

    for name, style in STRUCTURE_STYLE.items():

        idx = structures.get(name)

        if idx is None or np.asarray(idx).size == 0:
            continue

        pts = subsample(idx)
        x, y, z = to_mm(pts, voxel_mm)

        traces.append(
            go.Scatter3d(
                x=x, y=y, z=z,
                mode="markers",
                name=name,
                legendgroup=name,
                showlegend=show_legend,
                visible=True if style["default_on"] else "legendonly",
                marker=dict(
                    size=style["size"],
                    color=style["colour"],
                    opacity=style["opacity"],
                    line=dict(width=0),
                ),
                hovertemplate=f"{name}<extra></extra>",
                scene=scene,
            )
        )

    return traces


def anatomy_figure(
    base_structures,
    current_structures,
    voxel_mm=DEFAULT_VOXEL_MM,
    left_title="Planning CT (week 0)",
    right_title="Current anatomy",
    height=560,
):
    """
    Two linked 3D panels: planning anatomy on the left, current on the
    right. Rotating one does not rotate the other, but both start from
    the same camera so the comparison is fair at first glance.

    Returns None if plotly is unavailable, so the caller can degrade.
    """

    if not PLOTLY:
        return None

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=(left_title, right_title),
        horizontal_spacing=0.02,
    )

    for tr in _traces(base_structures, voxel_mm, "scene", True):
        fig.add_trace(tr, row=1, col=1)

    for tr in _traces(current_structures, voxel_mm, "scene2", False):
        fig.add_trace(tr, row=1, col=2)

    # Shared bounds so the two panels are directly comparable.
    all_idx = [
        v for v in list(base_structures.values())
            + list(current_structures.values())
        if v is not None and np.asarray(v).size > 0
    ]

    if all_idx:
        joined = np.concatenate([np.asarray(v) for v in all_idx])
        x, y, z = to_mm(joined, voxel_mm)
        pad = 8.0
        ranges = dict(
            xaxis=dict(range=[x.min() - pad, x.max() + pad]),
            yaxis=dict(range=[y.min() - pad, y.max() + pad]),
            zaxis=dict(range=[z.min() - pad, z.max() + pad]),
        )
    else:
        ranges = {}

    camera = dict(eye=dict(x=1.6, y=1.5, z=0.9))

    axis_style = dict(
        showbackground=False,
        showticklabels=False,
        title="",
        showgrid=True,
        gridcolor="rgba(128,128,128,0.18)",
        zeroline=False,
    )

    scene_common = dict(
        camera=camera,
        aspectmode="data",
        xaxis={**axis_style, **ranges.get("xaxis", {})},
        yaxis={**axis_style, **ranges.get("yaxis", {})},
        zaxis={**axis_style, **ranges.get("zaxis", {})},
    )

    fig.update_layout(
        scene=scene_common,
        scene2=scene_common,
        height=height,
        margin=dict(l=0, r=0, t=32, b=0),
        legend=dict(
            orientation="h", yanchor="bottom", y=-0.06,
            xanchor="center", x=0.5, font=dict(size=11),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
    )

    return fig


# ==========================================================
# Overlay view
#
# Calibrated drift is small -- a few millimetres, because that is what
# the literature reports. Two separate panels at that scale look
# identical, which understates a change that genuinely matters
# dosimetrically. Drawing both time points in ONE scene, with the
# planning anatomy as a faint ghost behind the current solid one,
# makes a 4 mm shift plainly visible without exaggerating it.
# ==========================================================

def drift_preview(env, fraction):
    """
    Anatomy at an arbitrary fraction, without stepping the environment.

    structures_at() consumes random draws for the volume-loss
    subsampling, so the RNG state is saved and restored -- otherwise
    previewing the future would silently change the patient's actual
    trajectory.
    """

    state = env.drift.rng.get_state()

    try:
        out = env.drift.structures_at(env.base_structures, fraction)
    finally:
        env.drift.rng.set_state(state)

    return out


def _focus_ranges(structures, names, voxel_mm, pad=14.0):
    """Axis bounds tight around the named structures."""

    idx = [
        np.asarray(structures[n]) for n in names
        if structures.get(n) is not None
        and np.asarray(structures[n]).size > 0
    ]

    if not idx:
        return None

    joined = np.concatenate(idx)
    x, y, z = to_mm(joined, voxel_mm)

    return dict(
        xaxis=dict(range=[x.min() - pad, x.max() + pad]),
        yaxis=dict(range=[y.min() - pad, y.max() + pad]),
        zaxis=dict(range=[z.min() - pad, z.max() + pad]),
    )


def overlay_figure(
    base_structures,
    current_structures,
    voxel_mm=DEFAULT_VOXEL_MM,
    focus=None,
    show_shift_arrows=True,
    height=620,
    title="Planning anatomy (faint) versus current (solid)",
):
    """
    Both time points in one scene.

    focus: list of structure names to zoom to, or None for everything.
    """

    if not PLOTLY:
        return None

    fig = go.Figure()

    names = focus if focus else list(STRUCTURE_STYLE)

    for name in names:

        style = STRUCTURE_STYLE.get(name)

        if style is None:
            continue

        base = base_structures.get(name)
        curr = current_structures.get(name)

        visible = True if (focus or style["default_on"]) else "legendonly"

        # --- planning: ghost ---
        if base is not None and np.asarray(base).size > 0:
            x, y, z = to_mm(subsample(base), voxel_mm)
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z, mode="markers",
                name=f"{name} (week 0)",
                legendgroup=name, visible=visible,
                marker=dict(size=style["size"] * 0.85,
                            color=style["colour"],
                            opacity=min(0.18, style["opacity"]),
                            line=dict(width=0)),
                hovertemplate=f"{name} week 0<extra></extra>",
            ))

        # --- current: solid ---
        if curr is not None and np.asarray(curr).size > 0:
            x, y, z = to_mm(subsample(curr), voxel_mm)
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z, mode="markers",
                name=f"{name} (now)",
                legendgroup=name, visible=visible,
                marker=dict(size=style["size"],
                            color=style["colour"],
                            opacity=style["opacity"],
                            line=dict(width=0)),
                hovertemplate=f"{name} now<extra></extra>",
            ))

        # --- centroid displacement ---
        if (show_shift_arrows
                and base is not None and curr is not None
                and np.asarray(base).size > 0
                and np.asarray(curr).size > 0):

            a = centroid_mm(base, voxel_mm)
            b = centroid_mm(curr, voxel_mm)
            shift = float(np.linalg.norm(b - a))

            if shift >= 0.5:
                fig.add_trace(go.Scatter3d(
                    x=[a[0], b[0]], y=[a[1], b[1]], z=[a[2], b[2]],
                    mode="lines+markers",
                    name=f"{name} shift {shift:.1f} mm",
                    legendgroup=name, visible=visible,
                    line=dict(color=style["colour"], width=7),
                    marker=dict(size=[4, 8], color=style["colour"],
                                symbol=["circle", "diamond"]),
                    hovertemplate=(
                        f"{name} centroid moved {shift:.1f} mm"
                        "<extra></extra>"
                    ),
                ))

    ranges = (
        _focus_ranges(current_structures, names, voxel_mm)
        if focus else {}
    )

    axis_style = dict(
        showbackground=False, showticklabels=False, title="",
        showgrid=True, gridcolor="rgba(128,128,128,0.18)", zeroline=False,
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=13), x=0.5, xanchor="center"),
        scene=dict(
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.9)),
            aspectmode="data",
            xaxis={**axis_style, **(ranges or {}).get("xaxis", {})},
            yaxis={**axis_style, **(ranges or {}).get("yaxis", {})},
            zaxis={**axis_style, **(ranges or {}).get("zaxis", {})},
        ),
        height=height,
        margin=dict(l=0, r=0, t=36, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=-0.04,
                    xanchor="center", x=0.5, font=dict(size=10)),
        paper_bgcolor="rgba(0,0,0,0)",
    )

    return fig


# ==========================================================
# CT slice view
#
# The point cloud shows geometry but assumes the viewer already knows
# what they are looking at. A greyscale CT slice with coloured
# contours drawn on it is the view every clinician works from, and it
# is immediately legible to someone who has never seen a dose plan:
# it looks like a scan, because it is one.
#
# CT values live in ct.csv as a sparse index/value pair over the same
# 128^3 grid as everything else.
# ==========================================================

import pandas as pd
import matplotlib
from matplotlib.patches import Patch, FancyArrowPatch
import matplotlib.pyplot as plt

N_VOXELS = GRID * GRID * GRID

_CT_CACHE = {}

# Plain-language labels, so the legend explains itself.
PLAIN_NAMES = {
    "PTV70": "Tumour — needs full dose",
    "PTV63": "Tumour margin (intermediate dose)",
    "PTV56": "Tumour margin (lower dose)",
    "LeftParotid": "Left salivary gland — must be spared",
    "RightParotid": "Right salivary gland — must be spared",
    "SpinalCord": "Spinal cord — must be spared",
    "Brainstem": "Brainstem — must be spared",
    "Larynx": "Voice box — must be spared",
    "Esophagus": "Food pipe — must be spared",
    "Mandible": "Jaw bone",
}

SLICE_DEFAULT = ["PTV70", "LeftParotid", "RightParotid", "SpinalCord"]


def load_ct(patient_dir):
    """Dense 128^3 CT volume, cached per patient."""

    key = str(patient_dir)

    if key in _CT_CACHE:
        return _CT_CACHE[key]

    path = Path(patient_dir) / "ct.csv"

    if not path.exists():
        return None

    df = pd.read_csv(path, index_col=0)

    vol = np.zeros(N_VOXELS, dtype=np.float32)
    vol[df.index.to_numpy().astype(np.int64)] = (
        df["data"].to_numpy().astype(np.float32)
    )

    vol = vol.reshape(GRID, GRID, GRID)
    _CT_CACHE[key] = vol

    return vol


def slice_mask(idx, z, smooth=True):
    """
    Boolean 128x128 in-plane mask for one structure at slice z.

    smooth closes pinholes before drawing. The volume-loss model
    removes voxels at random, which is fine dosimetrically -- the mean
    over a random subsample is an unbiased estimate -- but renders as a
    moth-eaten blob rather than the smaller closed contour a clinician
    would actually draw. This is a DISPLAY-ONLY correction; the mask
    used for every dose calculation is untouched.
    """

    mask = np.zeros((GRID, GRID), dtype=bool)

    if idx is None:
        return mask

    idx = np.asarray(idx)
    sel = idx[(idx % GRID) == z]

    if sel.size == 0:
        return mask

    mask[sel // PLANE, (sel % PLANE) // GRID] = True

    if smooth and mask.sum() > 4:
        try:
            from scipy import ndimage
            mask = ndimage.binary_closing(
                mask, structure=np.ones((3, 3)), iterations=1
            )
            mask = ndimage.binary_fill_holes(mask)
        except Exception:
            pass

    return mask


def busiest_slice(structures, names=("LeftParotid", "RightParotid")):
    """
    The slice showing most of the structures we care about.

    Opening on a slice where the parotids are absent would be a poor
    first impression, so pick the one where they are largest.
    """

    counts = np.zeros(GRID, dtype=int)

    for name in names:
        idx = structures.get(name)
        if idx is None or np.asarray(idx).size == 0:
            continue
        z = np.asarray(idx) % GRID
        counts += np.bincount(z, minlength=GRID)

    if counts.sum() == 0:
        return GRID // 2

    return int(np.argmax(counts))


def slice_extent(ct_slice, pad=6):
    """Crop bounds around the patient, so air does not dominate."""

    body = ct_slice > (ct_slice.min() + 1e-3)

    if not body.any():
        return 0, GRID, 0, GRID

    rows = np.where(body.any(axis=1))[0]
    cols = np.where(body.any(axis=0))[0]

    return (
        max(0, rows.min() - pad), min(GRID, rows.max() + pad + 1),
        max(0, cols.min() - pad), min(GRID, cols.max() + pad + 1),
    )


def _draw_panel(ax, ct_slice, structures, z, title,
                ghost=None, extent=None, show_ghost_label=False):
    """One CT panel with contours drawn over it."""

    r0, r1, c0, c1 = extent if extent else (0, GRID, 0, GRID)

    window = ct_slice[r0:r1, c0:c1]

    lo, hi = np.percentile(window[window > 0], [1, 99]) \
        if (window > 0).any() else (0, 1)

    ax.imshow(window.T, cmap="gray", vmin=lo, vmax=hi,
              origin="lower", interpolation="bilinear")

    for name in SLICE_DEFAULT:

        style = STRUCTURE_STYLE.get(name)
        if style is None:
            continue

        colour = style["colour"]

        # ghost outline from the planning CT
        if ghost is not None:
            gmask = slice_mask(ghost.get(name), z)[r0:r1, c0:c1]
            if gmask.any():
                ax.contour(gmask.T.astype(float), levels=[0.5],
                           colors=[colour], linewidths=1.1,
                           linestyles="dashed", alpha=0.75)

        mask = slice_mask(structures.get(name), z)[r0:r1, c0:c1]

        if not mask.any():
            continue

        rgba = np.zeros((*mask.shape, 4))
        rgb = matplotlib.colors.to_rgb(colour)
        rgba[mask] = (*rgb, 0.38)

        ax.imshow(np.transpose(rgba, (1, 0, 2)), origin="lower",
                  interpolation="nearest")
        ax.contour(mask.T.astype(float), levels=[0.5],
                   colors=[colour], linewidths=1.8)

    ax.set_title(title, fontsize=11, pad=7)
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_edgecolor("#888")
        spine.set_linewidth(0.6)


def ct_slice_figure(
    patient_dir,
    base_structures,
    current_structures,
    z=None,
    right_label="Later in treatment",
    annotate=True,
):
    """
    Two CT panels: the planning scan and the same slice later, with
    contours drawn on. The planning outline is repeated on the right
    as a dashed ghost, so any movement shows up as a gap between the
    dashed and solid lines.

    Returns (figure, slice_index) or (None, None) if the CT is absent.
    """

    ct = load_ct(patient_dir)

    if ct is None:
        return None, None

    if z is None:
        z = busiest_slice(base_structures)

    ct_slice = ct[:, :, z]
    extent = slice_extent(ct_slice)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.3))

    _draw_panel(axes[0], ct_slice, base_structures, z,
                "Planning scan — week 0", extent=extent)

    _draw_panel(axes[1], ct_slice, current_structures, z,
                right_label, ghost=base_structures, extent=extent)

    # arrow showing in-plane parotid movement
    if annotate:
        r0, r1, c0, c1 = extent
        for name in ("LeftParotid", "RightParotid"):
            a = slice_mask(base_structures.get(name), z)
            b = slice_mask(current_structures.get(name), z)
            if not a.any() or not b.any():
                continue
            ay, ax_ = np.argwhere(a).mean(axis=0)
            by, bx_ = np.argwhere(b).mean(axis=0)
            if np.hypot(by - ay, bx_ - ax_) < 0.8:
                continue
            axes[1].add_patch(FancyArrowPatch(
                (ay - r0, ax_ - c0), (by - r0, bx_ - c0),
                arrowstyle="-|>", mutation_scale=13,
                color=STRUCTURE_STYLE[name]["colour"], linewidth=1.6,
            ))

    handles = [
        Patch(facecolor=STRUCTURE_STYLE[n]["colour"], alpha=0.6,
              edgecolor=STRUCTURE_STYLE[n]["colour"],
              label=PLAIN_NAMES.get(n, n))
        for n in SLICE_DEFAULT
        if current_structures.get(n) is not None
    ]

    handles.append(
        matplotlib.lines.Line2D(
            [], [], color="#999", linestyle="dashed",
            label="dashed = where it was at planning",
        )
    )

    fig.legend(handles=handles, loc="lower center", ncol=2,
               fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.09))

    fig.suptitle(
        f"Cross-section through the neck, slice {z}",
        fontsize=10, y=0.99,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))

    return fig, z
