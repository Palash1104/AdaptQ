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


def beam_plot(deltas_pct, bound_pct, colour):
    """Nine bars, one per beam, against the hard bound."""

    fig, ax = plt.subplots(figsize=(4.2, 2.3))

    ax.bar(np.arange(1, len(deltas_pct) + 1), deltas_pct,
           color=colour, alpha=0.85, width=0.62)

    ax.axhline(0, color="#666", linewidth=0.8)
    ax.axhline(bound_pct, color="#B33A1A", linestyle="--", linewidth=0.8)
    ax.axhline(-bound_pct, color="#B33A1A", linestyle="--", linewidth=0.8)

    ax.set_ylim(-bound_pct * 1.35, bound_pct * 1.35)
    ax.set_xlabel("Beam", fontsize=8)
    ax.set_ylabel("Change (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", alpha=0.18)

    fig.tight_layout()
    return fig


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

    env = WarmStartCorrectionEnv(
        patient,
        correction_bound=bound,
        decision_points=decision_points,
        n_fractions=30,
        drift=AnatomicalDrift(seed=seed, n_fractions=30),
    )
    env.reset()

    st.session_state.env = env
    st.session_state.history = []
    st.session_state.finished = False
    st.session_state.start_score = env.treatment_objective()
    st.session_state.start_violations = env.constraint_violations()


# ==========================================================
# Sidebar
# ==========================================================

st.sidebar.title("AdaptQ")
st.sidebar.caption(
    "Bounded correction of an approved radiotherapy plan"
)

if not DATA_DIR.exists():
    st.error(f"Dataset not found at {DATA_DIR.resolve()}")
    st.stop()

patients = list_patients(DATA_DIR)
names = [p.name for p in patients]

chosen = st.sidebar.selectbox("Patient", names)
bound = st.sidebar.slider(
    "Correction bound", 0.01, 0.20, 0.05, 0.01,
    help="Hard limit on how far any beam may move from the approved plan"
)
checkpoints = st.sidebar.slider("Checkpoints", 3, 6, 5)
seed = st.sidebar.number_input("Drift seed", 0, 9999, 42)

if st.sidebar.button("Start case", type="primary", use_container_width=True):
    start_case(patients[names.index(chosen)], bound, checkpoints, seed)

st.sidebar.divider()
st.sidebar.caption(
    "Quantum policy runs on a **noiseless simulator**, not hardware. "
    "Anatomical drift is simulated, calibrated so end-of-course parotid "
    "mean dose rises ~2-3 Gy as reported in the literature."
)

if "env" not in st.session_state:
    st.title("AdaptQ")
    st.markdown(
        "An approved radiotherapy plan silently goes out of date as the "
        "patient's anatomy changes during treatment. Re-planning costs "
        "4-8 hours of physicist time, so in practice it rarely happens.\n\n"
        "This demo walks one patient through their course. At each "
        "checkpoint, two agents propose the **smallest bounded correction** "
        "to the approved plan. You decide which, if either, to apply."
    )
    st.info("Pick a patient in the sidebar and press **Start case**.")
    st.stop()


# ==========================================================
# Current state
# ==========================================================

env = st.session_state.env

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
        + ", ".join(f"{r['Structure']} ({r['_voxels']} voxels)" for r in small)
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

    summaries = []
    cols = st.columns(len(options))

    for col, (label, action, colour) in zip(cols, options):

        s = proposal_summary(env, action, current_rows, current_score)
        summaries.append((label, action, s))

        with col:
            st.markdown(f"**{label}**")
            st.caption(describe_action(s["group_scale"]))

            st.pyplot(beam_plot(s["deltas_pct"],
                                env.correction_bound * 100, colour))

            m1, m2 = st.columns(2)
            m1.metric("Violations", s["violations"],
                      delta=s["violations"] - current_violations,
                      delta_color="inverse")
            m2.metric("Score", f"{s['score']:.2f}",
                      delta=f"{s['score_delta']:+.2f}")

            st.caption(
                f"largest single beam change {s['max_change_pct']:.1f}%"
            )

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
                _, reward, done = env.step(action)
                st.session_state.history.append(
                    {
                        "checkpoint": env.step_index,
                        "decision": label,
                        "change": f"{s['max_change_pct']:.1f}%",
                        "violations": env.constraint_violations(),
                        "score": round(env.treatment_objective(), 2),
                    }
                )
                st.session_state.finished = done
                st.rerun()

    with dcols[-1]:
        if st.button("Reject all", use_container_width=True):
            _, reward, done = env.step(np.zeros(action_dim))
            st.session_state.history.append(
                {
                    "checkpoint": env.step_index,
                    "decision": "No correction",
                    "change": "0.0%",
                    "violations": env.constraint_violations(),
                    "score": round(env.treatment_objective(), 2),
                }
            )
            st.session_state.finished = done
            st.rerun()


# ==========================================================
# History
# ==========================================================

if st.session_state.history:
    st.divider()
    st.subheader("Decisions this course")
    st.dataframe(st.session_state.history, hide_index=True,
                 use_container_width=True)
