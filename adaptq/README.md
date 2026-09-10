# AdaptQ — Warm-Start Correction for Adaptive Radiotherapy

Quantum reinforcement learning for **minimal bounded correction** of an
approved radiotherapy plan as patient anatomy drifts across a treatment
course.

---

## What changed from your previous version

| | Before | Now |
|---|---|---|
| Dataset | OpenKBP (no dose engine) | **OpenKBP-Opt** (dose influence matrix) |
| Action | multiply dose inside a mask — physically impossible | **beam weights**, `dose = D @ w`, `w >= 0` |
| Task | de-novo planning (what everyone does) | **bounded correction of an approved plan** |
| Time | none — one-shot | **30 fractions, 5 decision points, drifting anatomy** |
| Training budget | 4 patients × 10 steps = 40 transitions | 60 patients × 80 updates ≈ 24,000 transitions |
| Baselines | classical PPO only | **do-nothing + greedy heuristic** + classical PPO |
| Advantage est. | `returns - values` | GAE(λ) with bootstrapping |
| Quantum circuit | 1 sample per call, no re-uploading | **batched**, data re-uploading, in/out scaling |
| Gurobi | required by OpenKBP-Opt | **not required** — projected-gradient fluence fit |

---

## Files

| File | Purpose |
|---|---|
| `okbp_opt_data.py` | Loads OpenKBP-Opt, parses the dose influence matrix, fits baseline fluence, groups beamlets |
| `perturbation.py` | Inter-fraction anatomical drift model |
| `correction_env.py` | **The contribution.** Warm-start correction environment + two baselines |
| `common.py` | Rollout collection, GAE, evaluation — shared identically by both agents |
| `drl_agent.py` | Classical PPO (capacity-matched) |
| `quantum_ppo_agent.py` | Quantum PPO (VQC policy) |
| `train_agents.py` | Trains everything under one budget and seed |
| `sweep_correction_bounds.py` | **The headline experiment** |

---

## Setup

```bash
pip install tensorflow pennylane numpy pandas scipy

# Download OpenKBP-Opt reference-plans (10.19 GB) from the OneDrive
# link in https://github.com/ababier/open-kbp-opt
# Place so that this exists:
#   ../open-kbp-opt-data/reference-plans/pt_*/
```

## Run

```bash
# quick check on 5 patients
python train_agents.py --train-patients 4 --eval-patients 3 --updates 3

# full comparison
python train_agents.py

# the headline result
python sweep_correction_bounds.py
```

First run per patient fits a baseline fluence (a minute or two) and
caches it to `.npy`. Subsequent runs load instantly.

---

## Verify before you trust anything

**1. Does the dose influence matrix parse?**
```python
from okbp_opt_data import load_dose_influence_matrix
D = load_dose_influence_matrix("../open-kbp-opt-data/reference-plans/pt_241")
print(D.shape, D.nnz)
```
Expect `(2097152, 10580) 37594801` for pt_241.

The matrix ships as **`dij.npz`** -- a `scipy.sparse` COO archive
(`row`, `col`, `data`, `shape`, `format`), *not* a CSV. It is read
directly and rebuilt as float32 CSR (~310 MB). D's row index is the
same flat 128^3 voxel index used by `dose.csv` and the structure
masks, and its row support is exactly the possible-dose mask, so
nothing needs re-indexing. `_COLUMN_CANDIDATES` now only feeds a CSV
fallback for third-party re-exports.

Note the patient directories are `pt_241` ... `pt_340`, not `pt_1`.

**2. Does the fluence fit reconstruct the reference dose?**
```python
from okbp_opt_data import load_patient
import numpy as np
p = load_patient(".../pt_241", verbose=True)
err = np.linalg.norm(p["baseline_dose"] - p["reference_dose"]) \
    / np.linalg.norm(p["reference_dose"])
print(f"relative error: {err:.3f}")
```
Under ~0.15 is fine. Measured: **0.006 (pt_241), 0.007 (pt_242),
0.013 (pt_300), 0.009 (pt_340)** -- the beamlet basis reproduces the
reference dose almost exactly, and the fit takes ~6 s per patient.
Above ~0.3, raise `iterations` in `fit_fluence`. If it stays high, the
beamlet basis genuinely cannot represent that reference dose -- worth
reporting, not hiding.

**3. Does no-correction actually degrade?**
Run `train_agents.py` and look at the `no_correction` row. If drift
isn't hurting plan quality, there's nothing to correct — raise the
drift rates in `perturbation.py`. **Check this before training
anything.**

Measured with the default drift rates: `no_correction` scores
**-16.6** over 3 held-out patients (**-11.3 +/- 3.6** over a wider
8-patient probe, every patient negative). Drift clearly hurts, so the
defaults in `perturbation.py` do **not** need raising.

Note the degradation is driven by OAR overdose, not by loss of target
coverage: over 30 fractions the PTV terms drift *up* slightly, so the
violation *count* actually falls (3.67 -> 2.67) while the objective
drops. Read the objective, not the violation count.

---

## The headline figure

From `results/correction_sweep.csv`, plot `mean_improvement` against
`correction_bound`, one line per method.

Reading it: how much plan quality you recover for how much deviation
from the approved plan. The knee of that curve is a clinically
actionable recommendation, and no one has published it.

---

## Honest limitations — state these, don't hide them

1. **Anatomical drift is simulated.** OpenKBP-Opt has one planning CT
   per patient; RADCURE has no serial imaging either. Cite a source
   for whatever drift magnitudes you finally use.
2. **Beamlet grouping respects beam boundaries.** `beamlet_indices.csv`
   gives a gantry-angle label per beamlet (9 beams, in D's column
   order), so groups are allocated per beam and never straddle two
   beams. Within a beam the split is still contiguous.
3. **Baseline fluence is fitted, not the delivered clinical fluence.**
   Report the reconstruction error from check 2.
4. **Noiseless simulator.** Hardware results come later.

A jury respects a clearly stated simplification. It punishes a hidden
one.

---

## Why this makes quantum defensible

The action space is ~12 bounded scalars and each patient yields ~5
decision points. That is not a problem shrunk to fit a small circuit —
it is a clinically important problem whose natural size happens to
match what NISQ hardware can drive, in the small-sample regime where
variational quantum policies have their strongest theoretical case.

And the benchmark stands whether or not quantum wins. If it ties, you
have an open reproducible environment plus an honest negative result on
NISQ-scale QRL, which the field needs. Your project no longer depends
on quantum outperforming.
