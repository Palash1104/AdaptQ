"""
Read-only helpers for the AdaptQ clinical demo.

The environment's step() applies an action AND advances the treatment
clock in one go. A physicist reviewing a proposal needs to see its
effect BEFORE committing, so everything here computes candidate doses
and metrics without mutating the environment.

Nothing in this module writes to the env. correction_env.py and
perturbation.py are untouched.
"""

import numpy as np

from okbp_opt_data import (
    ALL_STRUCTURES,
    TARGET_NAMES,
    TARGET_PRESCRIPTIONS,
    OAR_LIMITS,
)


def candidate_fluence(env, action):
    """
    Mirror env._fluence() for a proposed action, without applying it.

    w = w0 * (1 + bound * action), clipped to the bound and to w >= 0.
    """

    action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

    group_scale = np.clip(
        1.0 + env.correction_bound * action,
        1.0 - env.correction_bound,
        1.0 + env.correction_bound,
    ).astype(np.float32)

    w = env.w0.copy()

    for g, idx in enumerate(env.groups):
        w[idx] *= group_scale[g]

    np.maximum(w, 0.0, out=w)

    return w, group_scale


def candidate_dose(env, action):
    """
    Dose this proposal would deliver to the CURRENT anatomy.

    Deliberately evaluated at the present fraction, not after further
    drift: the clinician is judging "if I apply this now, what does the
    patient receive", not forecasting next month.
    """

    w, group_scale = candidate_fluence(env, action)

    dose = np.asarray(env.D @ w, dtype=np.float32).ravel()

    return dose, group_scale


def structure_table(env, dose):
    """
    Per-structure clinical readout: the numbers a physicist actually
    looks at, with pass/fail against the protocol limit.
    """

    rows = []

    for name in ALL_STRUCTURES:

        idx = env.structure_indices.get(name)

        if idx is None or idx.size == 0:
            continue

        values = dose[idx]

        is_target = name in TARGET_PRESCRIPTIONS

        if is_target:
            limit = TARGET_PRESCRIPTIONS[name]
            metric = float(np.percentile(values, 5.0))   # D95
            label = "D95"
            ok = metric >= limit
        else:
            limit = OAR_LIMITS[name]
            metric = float(np.mean(values))              # mean dose
            label = "mean"
            ok = metric <= limit

        rows.append(
            {
                "Structure": name,
                "Metric": label,
                "Dose (Gy)": round(metric, 2),
                "Limit (Gy)": limit,
                "Status": "OK" if ok else "VIOLATED",
                "_ok": ok,
                "_target": is_target,
                "_voxels": int(idx.size),
            }
        )

    return rows


def count_violations(rows):
    return sum(1 for r in rows if not r["_ok"])


def plan_score(env, dose):
    """
    The environment's own objective, evaluated on a candidate dose.

    Duplicated here rather than called on env, because env's version
    reads env.current_dose. Kept identical in form so the number the
    demo shows matches the number the agent optimises.
    """

    score = 0.0

    for name, prescription in TARGET_PRESCRIPTIONS.items():

        idx = env.structure_indices.get(name)

        if idx is None or idx.size == 0:
            continue

        ratio = float(np.percentile(dose[idx], 5.0)) / prescription
        score += 10.0 * min(ratio, 1.0)

        if ratio > 1.07:
            score -= 10.0 * (ratio - 1.07)

    for name, limit in OAR_LIMITS.items():

        idx = env.structure_indices.get(name)

        if idx is None or idx.size == 0:
            continue

        ratio = float(np.mean(dose[idx])) / limit

        if ratio <= 1.0:
            score += 5.0 * (1.0 - ratio)
        else:
            score += max(-15.0, 15.0 * (1.0 - ratio))

    return float(score)


def dvh_curve(dose, idx, max_dose=80.0, points=160):
    """
    Cumulative dose-volume histogram: for each dose level, the fraction
    of the structure's volume receiving at least that dose.

    This is the standard clinical plot. A target should stay high and
    fall off a cliff at its prescription; an OAR should fall away early.
    """

    if idx is None or idx.size == 0:
        return np.array([]), np.array([])

    values = np.sort(dose[idx])[::-1]
    levels = np.linspace(0.0, max_dose, points)

    volume = np.searchsorted(
        values[::-1], levels, side="left"
    )
    volume = 100.0 * (values.size - volume) / values.size

    return levels, volume


def proposal_summary(env, action, baseline_rows, baseline_score):
    """
    Everything the UI needs to render one agent's proposal.
    """

    dose, group_scale = candidate_dose(env, action)

    rows = structure_table(env, dose)

    violations = count_violations(rows)
    score = plan_score(env, dose)

    fixed, broken = [], []

    base_ok = {r["Structure"]: r["_ok"] for r in baseline_rows}

    for r in rows:
        was_ok = base_ok.get(r["Structure"])
        if was_ok is None:
            continue
        if was_ok and not r["_ok"]:
            broken.append(r["Structure"])
        elif not was_ok and r["_ok"]:
            fixed.append(r["Structure"])

    return {
        "dose": dose,
        "rows": rows,
        "violations": violations,
        "score": score,
        "score_delta": score - baseline_score,
        "group_scale": group_scale,
        "deltas_pct": 100.0 * (group_scale - 1.0),
        "max_change_pct": float(np.max(np.abs(group_scale - 1.0)) * 100.0),
        "mean_change_pct": float(np.mean(np.abs(group_scale - 1.0)) * 100.0),
        "fixed": fixed,
        "broken": broken,
    }


def describe_action(group_scale, top_n=4):
    """
    Turn nine multipliers into the sentence a physicist would read.
    """

    deltas = 100.0 * (np.asarray(group_scale) - 1.0)
    order = np.argsort(-np.abs(deltas))[:top_n]

    parts = []

    for g in order:
        if abs(deltas[g]) < 0.05:
            continue
        direction = "up" if deltas[g] > 0 else "down"
        parts.append(f"beam {g + 1} {direction} {abs(deltas[g]):.1f}%")

    return ", ".join(parts) if parts else "no meaningful change"
