"""
AdaptQ clinical demo.

Walks one patient through a treatment course. At each checkpoint the
anatomy has drifted, the approved plan may have fallen out of
compliance, and both agents propose a bounded correction. The two
proposals are shown side by side and the user accepts one, or neither.

WHY BOTH ARE SHOWN RATHER THAN THE BETTER ONE AUTO-SELECTED
Picking the winner per patient at inference is selection on the test
set: you cannot know which agent is better in a real clinic until the
outcome is already known. It would also be clinically unsafe here,
because the objective and the violation count disagree -- every acting
method in our results improved the score while increasing violations.
So the human decides. That is both the honest evaluation and the
deployment model we are actually proposing.

Run:
    streamlit run demo_app.py
"""

from pathlib import Path

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from okbp_opt_data import (
    list_patients,
    TARGET_NAMES,
    OAR_NAMES,
    TARGET_PRESCRIPTIONS,
    OAR_LIMITS,
)
from correction_env import WarmStartCorrectionEnv, GreedyCorrectionBaseline
from perturbation import AnatomicalDrift
from demo_anatomy import (
    anatomy_figure,
    overlay_figure,
    ct_slice_figure,
    busiest_slice,
    drift_preview,
    migration_table,
    read_voxel_dimensions,
    PLOTLY,
)
from demo_helpers import (
    structure_table,
    count_violations,
    plan_score,
    dvh_curve,
    proposal_summary,
    describe_action,
)


DATA_DIR = Path("../open-kbp-opt-data/reference-plans")
MODELS_DIR = Path("models")

PLOT_STRUCTURES = ["PTV70", "PTV63", "LeftParotid", "RightParotid",
                   "SpinalCord", "Brainstem"]

COLOURS = {
    "PTV70": "#B33A1A", "PTV63": "#D8703F", "PTV56": "#E8A87C",
    "LeftParotid": "#1F7A7A", "RightParotid": "#3FA7A7",
    "SpinalCord": "#7C5CBF", "Brainstem": "#5A3FA0",
    "Larynx": "#8A8A8A", "Esophagus": "#A0A0A0", "Mandible": "#BEBEBE",
}


st.set_page_config(page_title="AdaptQ", layout="wide")


# ==========================================================
# Session state
#
# Initialised explicitly rather than relying on st.stop() to
# short-circuit the script. st.stop() behaves differently across
# Streamlit versions, and if it fails to halt, the rest of the page
# reads st.session_state.env before a case has been started.
# Branching on a value that always exists is version-proof.
# ==========================================================

for key, default in [
    ("env", None),
    ("history", []),
    ("finished", False),
    ("start_score", 0.0),
    ("start_violations", 0),
    ("error", None),
    ("patient_dir", None),
    ("base_structures", None),
    ("voxel_mm", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ==========================================================
# Model loading
# ==========================================================

@st.cache_resource(show_spinner="Loading trained agents...")
def load_agents(state_dim, action_dim):
    """
    Returns (classical, quantum, note). Either may be None if its
    saved weights are missing -- the demo still runs with whichever
    loaded.
    """

    from drl_agent import PPOAgent
    from quantum_ppo_agent import QuantumPPOAgent

    notes = []
    classical = quantum = None

    try:
        classical = PPOAgent(state_dim=state_dim, action_dim=action_dim)
        classical.load(MODELS_DIR, prefix="classical")
    except Exception as e:
        classical = None
        notes.append(f"classical agent not loaded: {e}")

    try:
        quantum = QuantumPPOAgent(
            state_dim=state_dim,
            quantum_dim=action_dim,
            action_dim=action_dim,
            n_layers=3,
        )
        quantum.load(MODELS_DIR, prefix="quantum")
    except Exception as e:
        quantum = None
        notes.append(f"quantum agent not loaded: {e}")

    return classical, quantum, notes


# ==========================================================
# Plots
# ==========================================================

def dvh_plot(env, doses, labels, styles):
    """Overlay DVH curves for several candidate plans."""

    fig, ax = plt.subplots(figsize=(7.5, 4.4))

    for name in PLOT_STRUCTURES:

        idx = env.structure_indices.get(name)

        if idx is None or idx.size == 0:
            continue

        for dose, label, style in zip(doses, labels, styles):
            x, y = dvh_curve(dose, idx)
            ax.plot(x, y, style, color=COLOURS.get(name, "#888"),
                    linewidth=1.7, alpha=0.9,
                    label=name if style == "-" else None)

        limit = TARGET_PRESCRIPTIONS.get(name, OAR_LIMITS.get(name))
        if limit:
            ax.axvline(limit, color=COLOURS.get(name, "#888"),
                       linestyle=":", linewidth=0.8, alpha=0.45)

    ax.set_xlabel("Dose (Gy)")
    ax.set_ylabel("Volume (%)")
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 101)
    ax.grid(alpha=0.18)
    ax.legend(fontsize=7, loc="upper right", ncol=2, framealpha=0.9)

    if len(doses) > 1:
        ax.set_title(
            f"solid = {labels[0]}   dashed = {labels[1]}", fontsize=9
        )

    fig.tight_layout()
    return fig


# Diverging colours for the direction of a beam change.
# More dose is warm, less dose is cool, near-zero is muted.
UP_COLOUR = "#D85A30"
DOWN_COLOUR = "#2E7BB8"
FLAT_COLOUR = "#7A7A7A"


def _beam_colour(frac):
    """frac is the change as a fraction of the bound, in [-1, 1]."""

    if abs(frac) < 0.06:
        return FLAT_COLOUR

    return UP_COLOUR if frac > 0 else DOWN_COLOUR


def beam_plot(deltas_pct, bound_pct, colour=None):
    """
    The nine beams drawn at their real gantry angles.

    A bar chart is legible but abstract. Arranging the beams around
    the patient the way the machine actually arranges them makes the
    proposal read as a physical instruction: this beam, entering from
    here, turns down by this much. Warm arrows add dose, cool arrows
    remove it, and arrow weight scales with magnitude against the
    hard bound.
    """

    deltas_pct = np.asarray(deltas_pct, dtype=float)
    n = len(deltas_pct)

    fig, ax = plt.subplots(figsize=(3.9, 3.9))

    # ---- patient ----
    ax.add_patch(plt.Circle((0, 0), 0.62, facecolor="#E8E4DE",
                            edgecolor="#B8B0A6", linewidth=1.0, zorder=2))
    ax.add_patch(plt.Circle((0, 0), 0.24, facecolor="#D85A30",
                            edgecolor="none", alpha=0.55, zorder=3))

    # ---- reference ring at the bound ----
    ax.add_patch(plt.Circle((0, 0), 1.38, facecolor="none",
                            edgecolor="#B33A1A", linewidth=0.7,
                            linestyle=(0, (3, 3)), alpha=0.5, zorder=1))

    for i, delta in enumerate(deltas_pct):

        angle = np.deg2rad(-90 + i * (360.0 / n))
        ux, uy = np.cos(angle), np.sin(angle)

        frac = float(np.clip(delta / max(bound_pct, 1e-9), -1.0, 1.0))
        mag = abs(frac)

        col = _beam_colour(frac)

        # arrow grows outward from the patient with magnitude
        r_in = 0.70
        r_out = 0.95 + 0.48 * mag

        ax.annotate(
            "",
            xy=(ux * r_in, uy * r_in),
            xytext=(ux * r_out, uy * r_out),
            arrowprops=dict(
                arrowstyle="-|>",
                color=col,
                linewidth=1.1 + 4.2 * mag,
                mutation_scale=9 + 12 * mag,
                shrinkA=0, shrinkB=0,
            ),
            zorder=4,
        )

        # beam number, always
        ax.text(ux * 1.66, uy * 1.66, str(i + 1),
                ha="center", va="center", fontsize=8,
                color="#888", zorder=5)

        # percentage, only when it is worth reading
        if mag >= 0.06:
            ax.text(ux * 2.02, uy * 2.02,
                    f"{delta:+.1f}%",
                    ha="center", va="center", fontsize=8.4,
                    color=col, fontweight="bold", zorder=5)

    ax.set_xlim(-2.45, 2.45)
    ax.set_ylim(-2.45, 2.45)
    ax.set_aspect("equal")
    ax.axis("off")

    fig.tight_layout(pad=0.2)
    return fig


def beam_strip(deltas_pct, bound_pct):
    """
    A compact signed bar strip under the ring.

    The ring shows where; this shows how much, side by side, which is
    easier to scan across three competing proposals.
    """

    deltas_pct = np.asarray(deltas_pct, dtype=float)
    n = len(deltas_pct)

    fig, ax = plt.subplots(figsize=(3.9, 1.15))

    colours = [
        _beam_colour(d / max(bound_pct, 1e-9)) for d in deltas_pct
    ]

    bars = ax.bar(np.arange(1, n + 1), deltas_pct, color=colours,
                  width=0.68, zorder=3)

    biggest = int(np.argmax(np.abs(deltas_pct)))
    bars[biggest].set_edgecolor("#222")
    bars[biggest].set_linewidth(1.3)

    ax.axhline(0, color="#666", linewidth=0.9, zorder=2)
    ax.axhline(bound_pct, color="#B33A1A", linestyle="--",
               linewidth=0.8, alpha=0.7)
    ax.axhline(-bound_pct, color="#B33A1A", linestyle="--",
               linewidth=0.8, alpha=0.7)

    ax.text(n + 0.55, bound_pct, "limit", fontsize=6.5,
            color="#B33A1A", va="center")

    ax.set_ylim(-bound_pct * 1.3, bound_pct * 1.3)
    ax.set_xlim(0.3, n + 1.3)
    ax.set_xticks(np.arange(1, n + 1))
    ax.set_xticklabels([str(i) for i in range(1, n + 1)], fontsize=6.5)
    ax.set_yticks([-bound_pct, 0, bound_pct])
    ax.set_yticklabels([f"-{bound_pct:.0f}%", "0", f"+{bound_pct:.0f}%"],
                       fontsize=6.5)
    ax.grid(axis="y", alpha=0.15, zorder=1)

    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)

    fig.tight_layout(pad=0.2)
    return fig


def beam_summary(deltas_pct, bound_pct):
    """One line of plain text describing the shape of the proposal."""

    d = np.asarray(deltas_pct, dtype=float)
    thresh = 0.06 * bound_pct

    up = int((d > thresh).sum())
    down = int((d < -thresh).sum())
    flat = len(d) - up - down

    parts = []
    if down:
        parts.append(f"**{down} down**")
    if up:
        parts.append(f"**{up} up**")
    if flat:
        parts.append(f"{flat} unchanged")

    return " · ".join(parts)


def status_rows(rows):
    """Strip private keys before display."""
    return [
        {k: v for k, v in r.items() if not k.startswith("_")}
        for r in rows
    ]


# ==========================================================
# Session
# ==========================================================

def start_case(patient, bound, decision_points, seed):
    """
    Build and reset the environment. On failure, leave env as None and
    record the message, so the page shows a readable error instead of
    a traceback against half-initialised state.
    """

    try:
        env = WarmStartCorrectionEnv(
            patient,
            correction_bound=bound,
            decision_points=decision_points,
            n_fractions=30,
            drift=AnatomicalDrift(seed=seed, n_fractions=30),
        )
        env.reset()
    except Exception as exc:
        st.session_state.env = None
        st.session_state.error = f"{type(exc).__name__}: {exc}"
        return

    st.session_state.env = env
    st.session_state.history = []
    st.session_state.finished = False
    st.session_state.error = None
    st.session_state.start_score = env.treatment_objective()
    st.session_state.start_violations = env.constraint_violations()

    # Planning-CT anatomy, copied before any drift is applied. This is
    # the "before" panel of the 3D view.
    st.session_state.patient_dir = str(patient)
    st.session_state.voxel_mm = read_voxel_dimensions(patient)
    st.session_state.base_structures = {
        k: (v.copy() if v is not None else None)
        for k, v in env.base_structures.items()
    }


# ==========================================================
# Sidebar
# ==========================================================

st.sidebar.title("AdaptQ")
st.sidebar.caption(
    "Bounded correction of an approved radiotherapy plan"
)

if not DATA_DIR.exists():
    st.error(
        f"Dataset not found at {DATA_DIR.resolve()}\n\n"
        f"Expected OpenKBP-Opt reference-plans one level above this "
        f"folder. Edit DATA_DIR at the top of demo_app.py if it lives "
        f"somewhere else."
    )
    patients, names = [], []
else:
    patients = list_patients(DATA_DIR)
    names = [p.name for p in patients]

if names:

    chosen = st.sidebar.selectbox("Patient", names)

    bound = st.sidebar.slider(
        "Correction bound", 0.01, 0.20, 0.05, 0.01,
        help="Hard limit on how far any beam may move from the "
             "approved plan"
    )
    checkpoints = st.sidebar.slider("Checkpoints", 3, 6, 5)
    seed = st.sidebar.number_input("Drift seed", 0, 9999, 42)

    b1, b2 = st.sidebar.columns(2)

    if b1.button("Start case", type="primary", use_container_width=True):
        with st.spinner("Loading patient..."):
            start_case(
                patients[names.index(chosen)], bound, checkpoints, seed
            )
        st.rerun()

    if b2.button("Reset", use_container_width=True):
        st.session_state.env = None
        st.session_state.history = []
        st.session_state.finished = False
        st.session_state.error = None
        st.rerun()

st.sidebar.divider()
st.sidebar.caption(
    "Quantum policy runs on a **noiseless simulator**, not hardware. "
    "Anatomical drift is simulated, calibrated so end-of-course parotid "
    "mean dose rises ~2-3 Gy as reported in the literature."
)

env = st.session_state.get("env")

if env is None:

    st.title("AdaptQ")
    st.markdown(
        "An approved radiotherapy plan silently goes out of date as the "
        "patient's anatomy changes during treatment. Re-planning costs "
        "4-8 hours of physicist time, so in practice it rarely happens."
        "\n\n"
        "This demo walks one patient through their course. At each "
        "checkpoint, three policies propose the **smallest bounded "
        "correction** to the approved plan. You decide which, if any, "
        "to apply."
    )

    if st.session_state.get("error"):
        st.error(f"Could not load that patient.\n\n"
                 f"{st.session_state['error']}")
    elif names:
        st.info("Pick a patient in the sidebar and press **Start case**.")

    st.caption(
        "First load of a patient fits the baseline fluence, which takes "
        "a minute or two. It is cached afterwards."
    )

else:

    # ======================================================
    # Current state
    # ======================================================

    current_rows = structure_table(env, env.current_dose)
    current_violations = count_violations(current_rows)
    current_score = plan_score(env, env.current_dose)

    state_dim = env.state_dim
    action_dim = env.action_dim

    classical, quantum, load_notes = load_agents(state_dim, action_dim)

    for note in load_notes:
        st.sidebar.warning(note)

    st.title(f"{env.data['name']}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fraction", f"{env.current_fraction} of {env.n_fractions}")
    c2.metric("Checkpoint", f"{env.step_index + 1} of {env.decision_points}")
    c3.metric("Constraints violated", current_violations,
              delta=current_violations - st.session_state.start_violations,
              delta_color="inverse")
    c4.metric("Plan score", f"{current_score:.2f}",
              delta=f"{current_score - st.session_state.start_score:+.2f}")

    if env.step_index == 0:
        st.caption(
            "This is the approved plan on the planning anatomy. Advance to "
            "see how it holds up as the patient changes."
        )

    newly_broken = [
        r["Structure"] for r in current_rows if not r["_ok"] and not r["_target"]
    ]

    if current_violations > st.session_state.start_violations:
        st.warning(
            f"**Plan has drifted out of compliance.** "
            f"Currently violated: {', '.join(newly_broken) or 'targets'}"
        )

    st.subheader("Current plan on today's anatomy")

    left, right = st.columns([1.15, 1])

    with left:
        st.pyplot(dvh_plot(env, [env.current_dose], ["current"], ["-"]))

    with right:
        st.dataframe(status_rows(current_rows), hide_index=True,
                     use_container_width=True, height=330)

    small = [r for r in current_rows if r["_voxels"] < 150]
    if small:
        st.caption(
            "Small-volume contours (statistics are noisy): "
            + ", ".join(
                f"{r['Structure']} ({r['_voxels']} voxels)" for r in small
            )
        )

    # ======================================================
    # 3D anatomy: planning CT versus today
    # ======================================================

    with st.expander("Anatomy in 3D — what actually changed",
                     expanded=(env.step_index > 0)):

        base_structures = st.session_state.get("base_structures")
        voxel_mm = st.session_state.get("voxel_mm")

        if not PLOTLY:
            st.info(
                "Install plotly for the interactive 3D view:  "
                "`pip install plotly`"
            )

        elif base_structures is None:
            st.info("Start a case to see the anatomy.")

        else:

            vc1, vc2 = st.columns([1.5, 1])

            view = vc1.radio(
                "View",
                ["CT scan", "3D overlay", "3D side by side",
                 "3D parotids, zoomed"],
                horizontal=True,
                label_visibility="collapsed",
            )

            at_end = vc2.checkbox(
                "Preview end of course",
                value=False,
                help="Show fraction 30 anatomy without advancing the "
                     "patient. Does not affect the case.",
            )

            if at_end:
                shown = drift_preview(env, env.n_fractions)
                shown_label = f"fraction {env.n_fractions} (preview)"
            else:
                shown = env.structure_indices
                shown_label = f"fraction {env.current_fraction}"

            fig = None

            if view == "CT scan":

                st.caption(
                    "The actual planning CT, sliced across the neck. "
                    "Coloured regions are the structures the physicist "
                    "outlined. On the right, the **dashed line shows "
                    "where each organ was at planning** — the gap "
                    "between dashed and solid is the movement."
                )

                zmax = 127
                default_z = busiest_slice(base_structures)

                z = st.slider(
                    "Slice through the neck",
                    0, zmax, default_z,
                    help="Move up and down the neck, like scrolling "
                         "through a scan",
                )

                fig_ct, _ = ct_slice_figure(
                    st.session_state.patient_dir,
                    base_structures, shown, z=z,
                    right_label=shown_label.capitalize(),
                )

                if fig_ct is None:
                    st.warning(
                        "ct.csv not found for this patient — the 3D "
                        "views still work."
                    )
                else:
                    st.pyplot(fig_ct, use_container_width=True)

            elif view == "3D side by side":
                fig = anatomy_figure(
                    base_structures, shown,
                    voxel_mm=voxel_mm,
                    right_title=shown_label.capitalize(),
                )
            elif view == "3D parotids, zoomed":
                fig = overlay_figure(
                    base_structures, shown, voxel_mm=voxel_mm,
                    focus=["LeftParotid", "RightParotid", "PTV70"],
                    title=f"Parotids: week 0 (faint) vs {shown_label}",
                )
                st.caption(
                    "Cropped tight to the salivary glands. Faint cloud "
                    "is week 0, solid is now, and the thick line marks "
                    "how far the centre moved."
                )
            else:
                fig = overlay_figure(
                    base_structures, shown, voxel_mm=voxel_mm,
                    title=f"Week 0 (faint) vs {shown_label}",
                )
                st.caption(
                    "Both time points in one view. Faint cloud is week "
                    "0, solid is now."
                )

            if view != "CT scan" and fig is not None:
                st.plotly_chart(fig, use_container_width=True)

            moves = migration_table(base_structures, shown, voxel_mm)

            if moves:
                st.markdown("**Displacement since planning**")
                st.dataframe(moves, hide_index=True,
                             use_container_width=True)
                st.caption(
                    "The dose field has not moved. The organs have moved "
                    "through it \u2014 which is why a plan approved in "
                    "week 0 can be out of compliance by week 3 with the "
                    "machine delivering exactly the same instruction."
                )
            else:
                st.info(
                    "No displacement yet \u2014 this is the planning "
                    "anatomy. Tick **Preview end of course** above, or "
                    "advance a checkpoint, to see the drift."
                )


    # ==========================================================
    # Proposals
    # ==========================================================

    if st.session_state.finished:
        st.success("Treatment course complete.")

    else:
        st.divider()
        st.subheader("Proposed corrections")
        st.caption(
            f"Each beam may move at most ±{env.correction_bound:.0%} from the "
            "approved plan. Both proposals are shown; you choose."
        )

        state = env.get_state()

        options = []

        if classical is not None:
            options.append(("Classical policy", classical.predict_action(state),
                            "#3F6FA7"))

        if quantum is not None:
            options.append(("Quantum policy (simulated)",
                            quantum.predict_action(state), "#7C5CBF"))

        options.append(("Heuristic baseline",
                        GreedyCorrectionBaseline(env).predict_action(state),
                        "#8A8A8A"))

        st.markdown(
            "<div style='font-size:0.85rem;color:#888;margin-bottom:0.6rem'>"
            "Beams drawn at their real gantry angles around the patient. "
            "<span style='color:#D85A30;font-weight:600'>&#9654; warm = "
            "more dose</span> &nbsp;·&nbsp; "
            "<span style='color:#2E7BB8;font-weight:600'>&#9654; cool = "
            "less dose</span> &nbsp;·&nbsp; arrow weight scales with the "
            "size of the change. Dashed ring marks the hard limit."
            "</div>",
            unsafe_allow_html=True,
        )

        summaries = []
        cols = st.columns(len(options))

        for col, (label, action, colour) in zip(cols, options):

            s = proposal_summary(env, action, current_rows, current_score)
            summaries.append((label, action, s))

            with col:
                st.markdown(f"**{label}**")
                st.caption(describe_action(s["group_scale"]))

                bound_pct = env.correction_bound * 100

                st.pyplot(beam_plot(s["deltas_pct"], bound_pct))
                st.pyplot(beam_strip(s["deltas_pct"], bound_pct))

                st.markdown(
                    "<div style='text-align:center;font-size:0.87rem;"
                    "margin:-0.5rem 0 0.4rem 0'>"
                    f"{beam_summary(s['deltas_pct'], bound_pct)}"
                    "<br><span style='color:#888;font-size:0.8rem'>"
                    f"largest change {s['max_change_pct']:.1f}% "
                    f"of {bound_pct:.0f}% allowed</span></div>",
                    unsafe_allow_html=True,
                )

                m1, m2 = st.columns(2)
                m1.metric("Violations", s["violations"],
                          delta=s["violations"] - current_violations,
                          delta_color="inverse")
                m2.metric("Score", f"{s['score']:.2f}",
                          delta=f"{s['score_delta']:+.2f}")

                if s["fixed"]:
                    st.success("Brings back under limit: "
                               + ", ".join(s["fixed"]))
                if s["broken"]:
                    st.error("Pushes over limit: " + ", ".join(s["broken"]))

        st.divider()
        st.subheader("Resulting dose")

        pick = st.radio(
            "Preview",
            [lbl for lbl, _, _ in summaries],
            horizontal=True,
            label_visibility="collapsed",
        )

        chosen_idx = [lbl for lbl, _, _ in summaries].index(pick)

        st.pyplot(dvh_plot(
            env,
            [env.current_dose, summaries[chosen_idx][2]["dose"]],
            ["current", pick],
            ["-", "--"],
        ))

        st.divider()
        st.subheader("Decision")

        dcols = st.columns(len(options) + 1)

        for i, (col, (label, action, s)) in enumerate(
            zip(dcols, summaries)
        ):
            with col:
                if st.button(f"Apply {label.split()[0].lower()}",
                             use_container_width=True, type="primary"):
                    # Captured BEFORE step(), because step() applies the
                    # correction and then advances the clock -- so the
                    # objective afterwards reflects the next checkpoint's
                    # drifted anatomy, not the effect of this correction.
                    # s["score"] is the corrected plan on TODAY's anatomy.
                    record = {
                        "Checkpoint": env.step_index + 1,
                        "Decision": label.split(" (")[0],
                        "Drifted score": round(current_score, 2),
                        "After correction": round(s["score"], 2),
                        "Recovered": f"{s['score_delta']:+.2f}",
                        "Largest change": f"{s['max_change_pct']:.1f}%",
                        "Violations": (
                            f"{current_violations} -> {s['violations']}"
                        ),
                    }

                    _, reward, done = env.step(action)

                    record["Score next checkpoint"] = round(
                        env.treatment_objective(), 2
                    )

                    st.session_state.history.append(record)
                    st.session_state.finished = done
                    st.rerun()

        with dcols[-1]:
            if st.button("Reject all", use_container_width=True):
                record = {
                    "Checkpoint": env.step_index + 1,
                    "Decision": "No correction",
                    "Drifted score": round(current_score, 2),
                    "After correction": round(current_score, 2),
                    "Recovered": "+0.00",
                    "Largest change": "0.0%",
                    "Violations": (
                        f"{current_violations} -> {current_violations}"
                    ),
                }

                _, reward, done = env.step(np.zeros(action_dim))

                record["Score next checkpoint"] = round(
                    env.treatment_objective(), 2
                )

                st.session_state.history.append(record)
                st.session_state.finished = done
                st.rerun()


    # ==========================================================
    # History
    # ==========================================================

    if st.session_state.history:

        st.divider()
        st.subheader("Decisions this course")

        st.caption(
            "**Drifted score** is the approved plan on that day's "
            "anatomy, before any correction. **After correction** is "
            "the same anatomy with the chosen adjustment applied. "
            "**Recovered** is the difference — what the correction "
            "bought. **Score next checkpoint** is where the plan stands "
            "once the clock advances and the anatomy drifts again."
        )

        st.dataframe(st.session_state.history, hide_index=True,
                     use_container_width=True)

        recovered = [
            float(h["Recovered"]) for h in st.session_state.history
        ]
        changes = [
            float(h["Largest change"].rstrip("%"))
            for h in st.session_state.history
        ]

        h1, h2, h3 = st.columns(3)
        h1.metric("Total recovered", f"{sum(recovered):+.2f}")
        h2.metric("Mean correction", f"{np.mean(changes):.1f}%")
        h3.metric(
            "Score vs planning",
            f"{env.treatment_objective():.2f}",
            delta=f"{env.treatment_objective() - st.session_state.start_score:+.2f}",
        )

        st.caption(
            "Total recovered is the plan quality the corrections bought "
            "back. It does not equal the change in overall score, "
            "because anatomy keeps drifting between checkpoints — the "
            "agent is running to stand still."
        )
