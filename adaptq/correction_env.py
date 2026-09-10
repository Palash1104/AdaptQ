"""
AdaptQ warm-start correction environment.

THIS IS THE PROJECT'S CONTRIBUTION.

Every other model trained on OpenKBP predicts a dose distribution from
scratch. This environment does something nobody in that lineage does:
it starts from an APPROVED PLAN, lets anatomy drift over a treatment
course, and asks the agent for the SMALLEST BOUNDED CORRECTION that
restores plan quality.

Why that framing matters
------------------------
* Clinically, a physicist re-planning in week 3 does not want a brand
  new plan they must re-verify from zero. They want the minimal change
  to the plan they already signed off on.
* Every action is a bounded perturbation of beam weights, so every
  output is auditable and physically deliverable (dose = D @ w, w >= 0).
* The decision is genuinely low-dimensional -- roughly a dozen bounded
  scalars. That is not a compromise made to fit a small quantum circuit;
  it is the natural size of the problem, which happens to match what
  NISQ hardware can drive today.

The headline experiment this environment enables
------------------------------------------------
Sweep correction_bound over {0.02, 0.05, 0.10, ...} and plot plan
quality recovered against correction magnitude allowed. That trade-off
curve does not exist in the literature and answers a question a
physicist would actually ask.

Action space
------------
action in [-1, 1]^n_groups. Each entry scales one beamlet group's
weight by up to +/- correction_bound:

    w_g <- w0_g * (1 + correction_bound * action_g)

The bound is a hard constraint on total deviation from the approved
plan, not a soft penalty.

Reward
------
    reward = (plan quality gained) - correction_penalty * (correction size)

so the agent is explicitly pushed toward minimal corrections, not just
any correction that works.
"""

import numpy as np

from okbp_opt_data import (
    load_patient,
    ALL_STRUCTURES,
    TARGET_NAMES,
    TARGET_PRESCRIPTIONS,
    OAR_LIMITS,
    DOSE_SCALE,
)
from perturbation import AnatomicalDrift


class WarmStartCorrectionEnv:

    def __init__(
        self,
        patient_dir,
        beam_subdivisions=1,
        correction_bound=0.05,
        n_fractions=30,
        decision_points=5,
        correction_penalty=0.02,
        drift=None,
        cache_dir=None,
        seed=None,
        verbose=False,
    ):

        self.data = load_patient(
            patient_dir,
            beam_subdivisions=beam_subdivisions,
            cache_dir=cache_dir,
            verbose=verbose,
        )

        self.D = self.data["D"]
        self.w0 = self.data["w0"]
        self.groups = self.data["groups"]
        self.base_structures = self.data["structure_indices"]
        self.structure_indices = dict(self.base_structures)
        self.possible_idx = self.data["possible_idx"]

        self.n_groups = len(self.groups)
        self.action_dim = self.n_groups

        self.correction_bound = correction_bound
        self.correction_penalty = correction_penalty

        self.n_fractions = n_fractions
        self.decision_points = decision_points

        # fractions elapsed between successive decisions
        self.fractions_per_decision = max(
            1, n_fractions // max(1, decision_points)
        )

        self.drift = drift if drift is not None else AnatomicalDrift(
            seed=seed
        )

        # per-group multiplier, relative to the approved plan
        self.group_scale = None
        self.step_index = 0
        self.current_fraction = 0
        self.current_dose = None

        self._initial_objective = None

    # ------------------------------------------------------
    # Dose computation
    # ------------------------------------------------------

    def _fluence(self):
        """Build the full fluence vector from per-group scales."""

        w = self.w0.copy()

        for g, idx in enumerate(self.groups):
            w[idx] *= self.group_scale[g]

        # Fluence cannot be negative. Physical constraint.
        np.maximum(w, 0.0, out=w)

        return w

    def _compute_dose(self):
        """
        Deliverable dose for the current plan, with anatomy drifted to
        the current fraction.
        """

        w = self._fluence()

        # Dose is ALWAYS exactly D @ w. Nothing is scaled afterwards.
        # Drift changes which voxels belong to each structure, not the
        # dose those voxels receive.
        self.structure_indices = self.drift.structures_at(
            self.base_structures, self.current_fraction
        )

        return np.asarray(self.D @ w, dtype=np.float32).ravel()

    # ------------------------------------------------------
    # Reset
    # ------------------------------------------------------

    def reset(self):
        """
        Start from the approved plan (no correction applied) at
        fraction 0, with a freshly drawn patient response profile.
        """

        self.drift.calibrate(
            self.data["baseline_dose"],
            self.base_structures,
            key=self.data["name"],
        )
        self.drift.new_patient()

        self.group_scale = np.ones(self.n_groups, dtype=np.float32)
        self.step_index = 0
        self.current_fraction = 0

        self.current_dose = self._compute_dose()
        self._initial_objective = self.treatment_objective()

        return self.get_state()

    # ------------------------------------------------------
    # Step
    # ------------------------------------------------------

    def step(self, action):
        """
        Apply a bounded correction, then advance the treatment course.
        """

        action = np.asarray(action, dtype=np.float32).reshape(-1)

        if action.shape != (self.action_dim,):
            raise ValueError(
                f"Expected action shape ({self.action_dim},), "
                f"got {action.shape}"
            )

        action = np.clip(action, -1.0, 1.0)

        objective_before = self.treatment_objective()

        # ---- apply bounded correction ----
        self.group_scale = np.clip(
            1.0 + self.correction_bound * action,
            1.0 - self.correction_bound,
            1.0 + self.correction_bound,
        ).astype(np.float32)

        # ---- advance the treatment course ----
        self.step_index += 1
        self.current_fraction += self.fractions_per_decision

        self.current_dose = self._compute_dose()

        objective_after = self.treatment_objective()

        # ---- reward ----
        quality_gain = objective_after - objective_before

        correction_size = float(
            np.mean(np.abs(self.group_scale - 1.0))
            / max(self.correction_bound, 1e-8)
        )

        reward = (
            quality_gain / 2.0
            - self.correction_penalty * correction_size
        )

        reward = float(np.clip(reward, -5.0, 5.0))

        done = self.step_index >= self.decision_points

        return self.get_state(), reward, done

    # ------------------------------------------------------
    # State
    # ------------------------------------------------------

    def get_state(self):
        """
        Compact clinical state.

        Per structure (10): mean/D95/D99/D1 normalised, presence flag,
        and headroom against its clinical constraint.
        Plus: current group scales, and normalised treatment progress.
        """

        features = []

        for name in ALL_STRUCTURES:

            idx = self.structure_indices.get(name)

            if idx is None:
                features.extend([0.0] * 6)
                continue

            values = self.current_dose[idx]

            mean_dose = float(np.mean(values))
            d95 = float(np.percentile(values, 5.0))
            d99 = float(np.percentile(values, 1.0))
            d1 = float(np.percentile(values, 99.0))

            # headroom: how far from the clinical constraint, signed
            if name in TARGET_PRESCRIPTIONS:
                limit = TARGET_PRESCRIPTIONS[name]
                headroom = (d95 - limit) / limit
            else:
                limit = OAR_LIMITS[name]
                headroom = (limit - mean_dose) / limit

            features.extend(
                [
                    mean_dose / DOSE_SCALE,
                    d95 / DOSE_SCALE,
                    d99 / DOSE_SCALE,
                    d1 / DOSE_SCALE,
                    1.0,
                    float(np.clip(headroom, -2.0, 2.0)),
                ]
            )

        # current correction state
        features.extend(
            ((self.group_scale - 1.0) / max(self.correction_bound, 1e-8))
            .astype(np.float32)
            .tolist()
        )

        # treatment progress
        features.append(self.current_fraction / max(self.n_fractions, 1))

        return np.asarray(features, dtype=np.float32)

    @property
    def state_dim(self):
        return len(ALL_STRUCTURES) * 6 + self.n_groups + 1

    # ------------------------------------------------------
    # Clinical metrics
    # ------------------------------------------------------

    def treatment_objective(self):
        """
        Plan quality score. Higher is better.

        BOUNDED AND PROPORTIONATE. Earlier versions used a 40x excess
        multiplier plus a flat 10-point cliff plus an integer violation
        cost. That turned a clinically modest 2-3 Gy parotid rise --
        the size actually reported mid-treatment -- into a double-digit
        score collapse, and the integer term destroyed the gradient.

        Here every structure contributes within a fixed range, so no
        single organ can dominate, and the OAR term is smooth with a
        3x steeper slope above the limit than below. That still
        discourages crossing a constraint without making the score
        hysterical about it.

            target   10 * min(D95 / prescription, 1.0)
                     minus 10 * (ratio - 1.07) above 1.07  [<=10]
            OAR      5  * (1 - ratio)          if ratio <= 1
                     15 * (1 - ratio)          if ratio >  1, floored
                                                          [-15, 5]

        Violations are still counted and reported, but are NOT part of
        the score -- an integer term gives the agent nothing to follow.
        The asymmetric OAR slope does that job smoothly.
        """

        score = 0.0

        for name, prescription in TARGET_PRESCRIPTIONS.items():

            idx = self.structure_indices.get(name)

            if idx is None or idx.size == 0:
                continue

            d95 = float(np.percentile(self.current_dose[idx], 5.0))

            ratio = d95 / prescription
            score += 10.0 * min(ratio, 1.0)
            if ratio > 1.07:
                score -= 10.0 * (ratio - 1.07)

        for name, limit in OAR_LIMITS.items():

            idx = self.structure_indices.get(name)

            if idx is None or idx.size == 0:
                continue

            ratio = float(np.mean(self.current_dose[idx])) / limit

            if ratio <= 1.0:
                score += 5.0 * (1.0 - ratio)
            else:
                score += max(-15.0, 15.0 * (1.0 - ratio))

        return float(score)

    def correction_magnitude(self):
        """
        Mean absolute deviation from the approved plan, as a fraction.
        This is the number a physicist would want to see.
        """

        if self.group_scale is None:
            return 0.0

        return float(np.mean(np.abs(self.group_scale - 1.0)))

    def constraint_violations(self):
        """Count of clinical constraints currently violated."""

        violations = 0

        for name, prescription in TARGET_PRESCRIPTIONS.items():
            idx = self.structure_indices.get(name)
            if idx is None:
                continue
            d95 = float(np.percentile(self.current_dose[idx], 5.0))
            if d95 < prescription:
                violations += 1

        for name, limit in OAR_LIMITS.items():
            idx = self.structure_indices.get(name)
            if idx is None:
                continue
            if float(np.mean(self.current_dose[idx])) > limit:
                violations += 1

        return violations

    def dvh_metrics(self):
        """Full per-structure DVH metrics for reporting."""

        metrics = {}

        for name in ALL_STRUCTURES:

            idx = self.structure_indices.get(name)

            if idx is None:
                continue

            values = self.current_dose[idx]

            metrics[name] = {
                "mean": float(np.mean(values)),
                "D99": float(np.percentile(values, 1.0)),
                "D95": float(np.percentile(values, 5.0)),
                "D1": float(np.percentile(values, 99.0)),
            }

        return metrics

    @property
    def initial_objective(self):
        return self._initial_objective


# ==========================================================
# Baselines to beat
# ==========================================================

class NoCorrectionBaseline:
    """
    Do nothing. This is current clinical practice: deliver the approved
    plan for all 30 fractions regardless of anatomical change.

    Any agent that cannot beat this is worthless. This is the single
    most important baseline in the whole project.
    """

    gamma = 0.99

    def get_action(self, state):
        return np.zeros(self._dim, dtype=np.float32), 0.0, 0.0

    def predict_action(self, state):
        return np.zeros(self._dim, dtype=np.float32)

    def predict_value(self, state):
        return 0.0

    def __init__(self, action_dim):
        self._dim = action_dim


class GreedyCorrectionBaseline:
    """
    Non-learning heuristic: nudge every group down when any OAR is over
    its limit, up when target coverage is short.

    A crude but honest classical alternative. If QRL cannot beat this,
    the learning is not adding anything.
    """

    gamma = 0.99

    def __init__(self, env, strength=0.6):
        self.env = env
        self.strength = strength
        self._dim = env.action_dim

    def predict_action(self, state):

        coverage_short = 0
        oar_over = 0

        for name in TARGET_NAMES:
            idx = self.env.structure_indices.get(name)
            if idx is None:
                continue
            d95 = float(np.percentile(self.env.current_dose[idx], 5.0))
            if d95 < TARGET_PRESCRIPTIONS[name]:
                coverage_short += 1

        for name, limit in OAR_LIMITS.items():
            idx = self.env.structure_indices.get(name)
            if idx is None:
                continue
            if float(np.mean(self.env.current_dose[idx])) > limit:
                oar_over += 1

        direction = 0.0

        if coverage_short > oar_over:
            direction = +self.strength
        elif oar_over > coverage_short:
            direction = -self.strength

        return np.full(self._dim, direction, dtype=np.float32)

    def get_action(self, state):
        return self.predict_action(state), 0.0, 0.0

    def predict_value(self, state):
        return 0.0
