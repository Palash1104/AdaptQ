"""
Inter-fraction anatomical drift for AdaptQ.

TWO CORRECTIONS FROM EARLIER VERSIONS

1. Drift moves STRUCTURES, not dose. Scaling dose inside an organ is
   not something beam weights can undo, which made the task unsolvable
   by construction. Here the organ migrates through a fixed dose field;
   dose remains exactly D @ w at all times.

2. Drift DIRECTION IS MEASURED, NOT ASSUMED. A hardcoded axis is a
   guess about anatomy, and a wrong guess moves organs into COOLER
   regions -- which makes plans improve on their own and destroys the
   premise. calibrate() probes the six axis directions against the
   baseline dose field and picks, per structure, the one that most
   increases its mean dose.

   Clinically this is also the right model: parotids migrate medially
   INTO the high-dose region as they lose volume.

STATE THIS IN YOUR WRITE-UP
Simulated deformation, not measured serial imaging. OpenKBP-Opt has one
planning CT per patient.
"""

import numpy as np


GRID = 128
PLANE = GRID * GRID
VOLUME = GRID * PLANE

# Six axis directions as flat-index offsets for one voxel of motion.
DIRECTIONS = {
    "+x": PLANE, "-x": -PLANE,
    "+y": GRID, "-y": -GRID,
    "+z": 1, "-z": -1,
}

# CALIBRATION TARGET: END-OF-COURSE MEAN DOSE RISE, IN Gy.
#
# Earlier versions calibrated on DISPLACEMENT (0.22 mm/day, from
# Lee et al.'s daily-MVCT measurements). That reproduced the published
# millimetres exactly but produced a ~20 Gy parotid dose rise, roughly
# 7x the published dosimetric effect.
#
# The reason: calibrate() moves each structure along the direction of
# STEEPEST dose increase, and moves it rigidly. Real medial migration
# is only roughly toward the hot region, and the lateral part of the
# gland moves ~3 mm inward while the medial part stays put. So a
# correct displacement along a worst-case direction badly overshoots
# the dose effect.
#
# So we calibrate on the DOSIMETRIC endpoint instead, which is both
# the clinically meaningful quantity and the one that is published:
# the ipsilateral parotid mean dose rises about 2.7 Gy by week 4
# (Vasquez Osorio et al.; consistent with the 15%/31% volume-loss
# series). calibrate() now solves for how far each structure must move
# to produce that rise in THIS patient's dose field.
#
# Displacement then falls out per patient rather than being imposed,
# which also handles the fact that a 6 mm shift means very different
# things in a steep gradient versus a flat one.
DOSE_RISE_TARGETS = {
    "LeftParotid":  3.0,
    "RightParotid": 3.0,
    "Larynx":       2.0,
    "Esophagus":    1.5,
    "Mandible":     1.0,
    "Brainstem":    0.3,
    "SpinalCord":   0.3,
}

# Volume lost over the whole course, as a fraction.
# Lee et al.: median total parotid loss 21.3 % (0.7 %/day).
VOLUME_LOSS = {
    "LeftParotid":  0.21,
    "RightParotid": 0.21,
    "Larynx":       0.08,
    "Esophagus":    0.06,
    "Mandible":     0.02,
    "PTV70":        0.15,
    "PTV63":        0.12,
    "PTV56":        0.10,
}

MAX_SEARCH_STEPS = 12

MIN_VOXELS = 20


class AnatomicalDrift:
    """
    Deforms structures over a treatment course.

    Direction AND magnitude are both calibrated per patient against
    that patient's own dose field, so the end-of-course dose rise
    matches published values regardless of how steep the local
    gradient happens to be.
    """

    def __init__(
        self,
        dose_targets=None,
        volume_loss=None,
        n_fractions=30,
        patient_variability=0.30,
        seed=None,
    ):
        self.dose_targets = dict(
            dose_targets if dose_targets is not None
            else DOSE_RISE_TARGETS
        )
        self.volume_loss = dict(
            volume_loss if volume_loss is not None else VOLUME_LOSS
        )
        self.n_fractions = max(1, int(n_fractions))
        self.patient_variability = patient_variability
        self.rng = np.random.RandomState(seed)

        self._factors = {}
        self._plan = {}          # name -> (unit_offset, total_steps)
        self._calibrated_for = None

    # --------------------------------------------------

    def calibrate(self, baseline_dose, base_structures, key=None):
        """
        For each structure, find the axis direction and the number of
        voxel steps that produce its target end-of-course dose rise in
        this patient's dose field.
        """

        if key is not None and self._calibrated_for == key:
            return

        self._plan = {}

        for name, idx in base_structures.items():

            target_rise = self.dose_targets.get(name, 0.0)

            if idx is None or idx.size == 0 or target_rise <= 0.0:
                self._plan[name] = (0, 0)
                continue

            here = float(np.mean(baseline_dose[idx]))

            best = (0, 0, 0.0)   # offset, steps, achieved rise

            for offset in DIRECTIONS.values():

                for steps in range(1, MAX_SEARCH_STEPS + 1):

                    moved = idx + offset * steps
                    moved = moved[(moved >= 0) & (moved < VOLUME)]

                    if moved.size < MIN_VOXELS:
                        break

                    rise = float(np.mean(baseline_dose[moved])) - here

                    if rise >= target_rise:
                        # first step count that reaches the target
                        if best[1] == 0 or steps < best[1]:
                            best = (offset, steps, rise)
                        break

                    # track the best partial approach as a fallback
                    if best[1] == 0 and rise > best[2]:
                        best = (offset, steps, rise)

            self._plan[name] = (best[0], best[1])

        self._calibrated_for = key

    # --------------------------------------------------

    def new_patient(self):
        self._factors = {
            name: max(0.0, 1.0 + self.rng.randn() * self.patient_variability)
            for name in set(self.dose_targets) | set(self.volume_loss)
        }

    # --------------------------------------------------

    def structures_at(self, base_structures, fraction_index):

        if not self._factors:
            self.new_patient()

        if fraction_index <= 0:
            return dict(base_structures)

        progress = min(1.0, fraction_index / self.n_fractions)
        out = {}

        for name, idx in base_structures.items():

            if idx is None or idx.size == 0:
                out[name] = idx
                continue

            factor = self._factors.get(name, 1.0)
            unit, total_steps = self._plan.get(name, (0, 0))

            steps = int(round(total_steps * factor * progress))

            moved = idx + unit * steps if (unit and steps) else idx
            moved = moved[(moved >= 0) & (moved < VOLUME)]

            if moved.size < MIN_VOXELS:
                moved = idx

            loss = self.volume_loss.get(name, 0.0) * factor * progress

            if loss > 0.0:
                keep = int(round(moved.size * max(0.0, 1.0 - loss)))
                keep = max(MIN_VOXELS, min(keep, moved.size))

                if keep < moved.size:
                    sel = self.rng.choice(
                        moved.size, size=keep, replace=False
                    )
                    moved = np.sort(moved[sel])

            out[name] = moved

        return out
