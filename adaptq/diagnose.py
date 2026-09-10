"""
Diagnose what is actually driving the objective.

Run this INSTEAD OF another blind parameter tweak. It prints, for one
patient with no correction applied:

  - each structure's dose at fraction 0 and at the end of the course
  - how many voxels it lost, how far it migrated
  - each structure's contribution to the score at both ends
  - which structures account for the total change

That tells you whether the degradation is coming from realistic
dosimetric drift or from an objective function that over-reacts to a
small dose change.

Usage
-----
    python diagnose.py
    python diagnose.py --patient pt_242
"""

import argparse
from pathlib import Path

import numpy as np

from okbp_opt_data import (
    load_patient,
    ALL_STRUCTURES,
    TARGET_PRESCRIPTIONS,
    OAR_LIMITS,
)
from correction_env import WarmStartCorrectionEnv
from perturbation import AnatomicalDrift


def structure_score(name, dose, idx):
    """Score contribution of one structure, matching the environment."""

    if idx is None or idx.size == 0:
        return 0.0, None, None

    values = dose[idx]

    if name in TARGET_PRESCRIPTIONS:
        presc = TARGET_PRESCRIPTIONS[name]
        d95 = float(np.percentile(values, 5.0))
        ratio = d95 / presc
        contrib = 10.0 * min(ratio, 1.05)
        return contrib, d95, ratio

    limit = OAR_LIMITS[name]
    mean = float(np.mean(values))
    ratio = mean / limit

    if ratio <= 1.0:
        contrib = 5.0 * (1.0 - ratio)
    else:
        contrib = max(-15.0, 15.0 * (1.0 - ratio))

    return contrib, mean, ratio


def main():

    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", default=None)
    ap.add_argument("--data-dir", default="../open-kbp-opt-data/reference-plans")
    ap.add_argument("--fractions", type=int, default=30)
    ap.add_argument("--decision-points", type=int, default=5)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)

    if args.patient:
        patient = data_dir / args.patient
    else:
        patient = sorted(
            p for p in data_dir.iterdir()
            if p.is_dir() and p.name.startswith("pt_")
        )[0]

    print(f"PATIENT: {patient.name}\n")

    env = WarmStartCorrectionEnv(
        patient,
        n_fractions=args.fractions,
        decision_points=args.decision_points,
        drift=AnatomicalDrift(seed=0, n_fractions=args.fractions),
    )

    env.reset()

    start_dose = env.current_dose.copy()
    start_struct = {k: (v.copy() if v is not None else None)
                    for k, v in env.structure_indices.items()}
    start_obj = env.treatment_objective()
    start_viol = env.constraint_violations()

    # run the whole course with NO correction
    done = False
    while not done:
        _, _, done = env.step(np.zeros(env.action_dim))

    end_dose = env.current_dose
    end_struct = env.structure_indices
    end_obj = env.treatment_objective()
    end_viol = env.constraint_violations()

    print(f"{'structure':<15}{'start':>9}{'end':>9}{'change':>9}"
          f"{'voxels':>14}{'score Δ':>10}")
    print("-" * 66)

    rows = []

    for name in ALL_STRUCTURES:

        i0 = start_struct.get(name)
        i1 = end_struct.get(name)

        if i0 is None or i0.size == 0:
            continue

        s0, v0, _ = structure_score(name, start_dose, i0)
        s1, v1, _ = structure_score(name, end_dose, i1)

        limit = TARGET_PRESCRIPTIONS.get(name, OAR_LIMITS.get(name))
        flag = ""

        if name in TARGET_PRESCRIPTIONS:
            if v1 < limit:
                flag = "  UNDER"
        else:
            if v1 > limit:
                flag = "  OVER"

        rows.append((name, v0, v1, s1 - s0))

        print(
            f"{name:<15}{v0:>9.2f}{v1:>9.2f}{v1 - v0:>+9.2f}"
            f"{i0.size:>7,}->{i1.size:<6,}{s1 - s0:>+10.2f}{flag}"
        )

    print("-" * 66)
    print(f"{'TOTAL':<15}{'':>9}{'':>9}{'':>9}{'':>14}"
          f"{end_obj - start_obj:>+10.2f}")
    print(f"\nobjective   {start_obj:+.2f}  ->  {end_obj:+.2f}")
    print(f"violations  {start_viol}  ->  {end_viol}")

    print("\nBIGGEST CONTRIBUTORS")
    for name, v0, v1, d in sorted(rows, key=lambda r: r[3])[:3]:
        share = 100.0 * d / (end_obj - start_obj) if end_obj != start_obj else 0
        print(f"  {name:<15}{d:>+8.2f}   ({share:.0f}% of the total change, "
              f"dose {v0:.1f} -> {v1:.1f} Gy)")

    print("\nSANITY CHECK")
    print("  Published parotid mean-dose rise mid-treatment is around")
    print("  2-3 Gy. If the dose changes above are in that range but the")
    print("  score change is large, the OBJECTIVE is over-reacting --")
    print("  not the drift model. Tune the objective, not the drift.")


if __name__ == "__main__":
    main()
