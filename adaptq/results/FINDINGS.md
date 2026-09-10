# AdaptQ — quantum policy investigation: findings

Why the quantum agent produced near-zero actions, what fixed it, and
what the four-arm comparison looks like once it was fixed.

All numbers here come from the CSVs beside this file. Every run is
**seed 42, single seed, no error bars across seeds** — see Limitations.

---

## 1. The failure: encoding-induced measurement concentration

The quantum agent used **2.8% of a 20% correction budget**. It was not
declining to act for reward reasons — the correction penalty was zero
in that run. The signal was destroyed inside the policy path.

Instrumenting each stage of the forward pass (`diagnostics()` in
`quantum_ppo_agent.py`) over 20 updates showed:

| upd | \|action\| | ⟨Z⟩ | ⟨Z⟩·output_scale | output_scale | g_vqc | g_cls |
|---|---|---|---|---|---|---|
| 1 | 0.045 | 0.043 | 0.042 | 0.995 | 1.9e-01 | 2.2e+00 |
| 10 | 0.110 | 0.051 | 0.051 | 0.999 | 1.5e-01 | 1.9e+00 |
| 20 | 0.145 | 0.059 | 0.060 | 1.009 | 1.9e-01 | 2.0e+00 |

This **rules out the two obvious explanations**:

- **Not a barren plateau.** `vqc_grad_norm` held at 0.10–0.28 for the
  whole run with no collapse. Gradients were never the problem.
- **Not head squashing.** The `Dense(32,tanh) → Dense(n,tanh)` head was
  *amplifying*, not compressing: 0.060 in → 0.145 out.

The circuit measurements themselves were dead: **⟨Z⟩ ≈ 0.05** where a
useful circuit gives O(0.5). `output_scale` never compensated, sitting
at its init of 1.0 (0.995 → 1.009 across 20 updates).

### Mechanism

`input_scale` was initialised to **π**. Isolating the circuit with
random tanh-range inputs and near-identity weights (`concentration.csv`,
q=9, L=3):

| input_scale | mean\|⟨Z⟩\| | sd(⟨Z⟩) | vqc grad norm |
|---|---|---|---|
| 0.50 | 0.516 | 0.122 | 1.62e-01 |
| 0.75 | 0.237 | **0.132** | 1.34e-01 |
| 1.00 | 0.096 | 0.097 | 7.41e-02 |
| **π** | **0.036** | 0.050 | **8.27e-03** |

The predicted 0.036–0.051 matches the 0.04–0.06 observed in training.

Deleting the ring CNOTs at scale π raises mean|⟨Z⟩| from 0.047 to 0.58,
so the cause is **large encoding angles combined with entanglement**,
which scrambles the state and drives every Pauli-Z expectation toward
zero. `sd(⟨Z⟩)` — the information that actually varies with the input
and therefore reaches the head — peaks near scale 0.75.

**The regime is self-trapping.** `input_scale` is trainable, but its
gradient at π is ~20× smaller than at 0.5, so it cannot escape the
region it was initialised into. Measured: run D ended training with
`mean_abs_angle = 2.09`; run B (init 0.75) ended at 0.41.

---

## 2. The fix: one initialisation constant

`init_input_scale: π → 0.75`, plus `init_output_scale: 1.0 → 3.0` to
put the smaller ⟨Z⟩ back into the head's useful range. No change to
circuit topology, layer count, qubit count, or any classical layer.
The classical projection and head were deliberately left untouched to
preserve capacity parity with the classical agent.

Controlled comparison (`depth_ablation.csv`, runs **B vs D** — same
depth, same everything, only the scale differs):

| | improvement | correction used | mean\|⟨Z⟩\| | mean_abs_angle |
|---|---|---|---|---|
| D (π) | −1.9235 | 0.0751 | 0.042 | 2.09 |
| **B (0.75)** | **−1.2666** | **0.1225** | **0.195** | **0.41** |

34% more degradation recovered, ⟨Z⟩ up 4.7×, and the agent now spends
its correction budget instead of hoarding it.

---

## 3. Re-concentration pressure persists during training

The fix improves the *initialisation*; it does not remove the
underlying pressure. In the bound-0.20 comparison run the projection
learns to push encoding angles back up, and ⟨Z⟩ decays accordingly:

| update | 1 | 10 | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|---|---|
| mean_abs_angle | 0.381 | 0.562 | 0.494 | 0.535 | 0.467 | 0.471 | 0.574 |
| mean\|⟨Z⟩\| | 0.289 | 0.105 | 0.135 | 0.090 | 0.186 | 0.220 | 0.149 |

`mean_abs_angle` ×1.50 and ⟨Z⟩ ×0.52 between update 1 and update 60.
The decay is non-monotonic and partially recovers, and the agent's
actions keep growing throughout (|action| 0.32 → 0.73), so this did not
prevent learning at this budget — but the drift is real and in the bad
direction.

**Not yet addressed.** Clamping or regularising the encoding scale is
the obvious next lever and was deliberately not attempted, to avoid
tuning toward a desired outcome.

---

## 4. Depth / expressivity trade-off

`depth_ablation.csv`, all at q=9, 40 updates, bound 0.20, penalty 0.0,
12 train / 10 eval patients. `no_correction` ≈ −3.0 in every run.

| run | layers | scale | improvement | correction | violations | mean\|⟨Z⟩\| | vqc_grad_norm |
|---|---|---|---|---|---|---|---|
| A | 1 | 0.75 | −1.4348 | 0.1563 | 3.80 | 0.414 | 1.80e-01 |
| **B** | **3** | **0.75** | **−1.2666** | 0.1225 | 3.90 | 0.195 | 3.51e-01 |
| C | 5 | 0.75 | −1.3015 | 0.0973 | 3.80 | 0.152 | 4.19e-01 |
| D | 3 | π | −1.9235 | 0.0751 | 4.10 | 0.042 | 1.55e-01 |

The two-factor design matters: the originally planned L=1/3/5 sweep at
π would have confounded depth with concentration, since shallower
circuits concentrate less at any given scale.

- **Depth peaks at L=3 and turns over.** A and C are both ~0.15 worse
  than B and within noise of each other.
- **The depth limit is forward-signal concentration, not vanishing
  gradients.** `vqc_grad_norm` *rises* monotonically with depth
  (0.180 → 0.351 → 0.419) — the opposite of a barren plateau. What
  falls monotonically is ⟨Z⟩ (0.414 → 0.195 → 0.152), and the
  correction the agent commits falls with it (0.156 → 0.123 → 0.097).

The B/D gap (0.66) is the robust finding. The A/B/C spread (0.17) is
small and single-seed; **do not claim L=3 beats L=1** without repeats.

---

## 5. Four-arm comparison — the result is operating-point dependent

`final_table.csv` and `paired_stats.csv`. Both: q=9, L=3, scale 0.75,
output_scale 3.0, 60 updates, 60 train / 40 eval held-out patients.

### Bound 0.05, penalty 0.02 (defaults)

| method | improvement | correction | violations |
|---|---|---|---|
| no_correction | −2.6537 | 0.0000 | 3.05 |
| **greedy** | **−1.7415** | 0.0255 | 3.88 |
| classical | −2.7180 | 0.0295 | 3.15 |
| quantum | −2.1974 | 0.0204 | 3.62 |

Paired vs no_correction: greedy +0.912 (30/40, p<1e-4), quantum +0.456
(35/40, p<1e-4), **classical −0.064 (15/40, p=0.15 — no better than
doing nothing)**.

**This operating point is not a valid quantum-vs-classical comparison.**
Quantum beats classical here (+0.521, 36/40, p<1e-4) only because the
classical arm fails to function at a 5% bound. Reporting that as a
quantum win would be misleading.

### Bound 0.20, penalty 0.02 — the working operating point

| method | improvement | correction | violations |
|---|---|---|---|
| no_correction | −2.6820 | 0.0000 | 3.05 |
| **classical** | **+0.2094** | 0.1606 | 4.10 |
| greedy | −0.0050 | 0.1080 | 3.62 |
| quantum | −0.0750 | 0.1468 | 4.15 |

Paired comparisons (n=40):

| comparison | mean Δ | wins | p |
|---|---|---|---|
| classical vs no_correction | +2.891 | 31/40 | 6.5e-07 |
| greedy vs no_correction | +2.677 | 29/40 | 1.0e-04 |
| quantum vs no_correction | +2.607 | 34/40 | 3.3e-08 |
| **quantum vs classical** | **−0.284** | **12/40** | **0.034** |
| greedy vs classical | −0.214 | 22/40 | 0.50 |
| greedy vs quantum | +0.070 | 29/40 | 0.83 |

**All three methods now strongly beat doing nothing**, recovering
essentially all of the ~2.7-point degradation. Classical is the only
arm to finish net-positive.

**Classical beats quantum** at the working operating point: −0.284,
quantum winning only 12 of 40 patients, p=0.034. Greedy is statistically
indistinguishable from both (p=0.50 and p=0.83).

So the honest summary is: **the encoding fix took the quantum agent
from inert to competitive — from 2.8% budget use and no measurable
benefit, to recovering as much degradation as a tuned heuristic — but
it does not beat capacity-matched classical PPO.** The remaining gap is
small in absolute terms (0.28 on a ~2.7-point scale) but consistent
across patients.

One caveat on the violation counts: every acting method *increases*
violations relative to no_correction (3.05 → 3.6–4.2) while improving
the objective. The objective and the violation count disagree about
what a good plan is at this bound. That tension is worth resolving
before any clinical claim.

---

## 6. Bugs fixed along the way

Both were in diagnostics, not in the policy, but both corrupted the
evidence used to reason about the policy:

1. **`_record_grad_norms` keyed by `v.name`.** Keras 3 names every
   Dense variable just `kernel`/`bias`, so all four classical layers
   collided into two dict entries, and any name-based lookup of the
   classical gradient silently returned 0. Now keyed by object identity
   for the standalone variables and by index otherwise, with a
   `classical_total` control.
2. **`tf.cast(r, tf.float32)` on circuit output** discarded the
   imaginary part of a complex tensor. Pauli-Z expectations are
   Hermitian so the value was unaffected, but it emitted hundreds of
   warnings per run and was the wrong expression. Now `tf.math.real`.

Also: `treatment_objective()` previously credited target coverage up to
105% of prescription, so both agents gained score by scaling beams up
and dragging OARs over their limits. Coverage now saturates at 100%
with a penalty above 107%. Verified against `diagnose.py` that parotid
drift is unchanged at +1.87 / +1.43 Gy.

---

## 7. Limitations — state these, do not bury them

1. **Single seed (42), no error bars across seeds.** Every paired
   p-value here measures consistency *across patients within one seed*,
   not stability across seeds. The B/D scale effect and the
   all-arms-beat-no_correction result are large enough to survive; the
   0.28 classical-vs-quantum gap and the L=3 depth preference are not
   established until repeated.
2. **Anatomical drift is simulated.** OpenKBP-Opt has one planning CT
   per patient and no serial imaging. Magnitudes are calibrated to
   published mid-treatment parotid rises (+1.4 to +1.9 Gy here) but the
   deformation model is not measured patient data.
3. **Baseline fluence is fitted, not the delivered clinical fluence.**
   Projected-gradient reconstruction error is 0.6–1.3% of the reference
   dose across sampled patients.
4. **Noiseless simulator.** `default.qubit`, exact expectation values,
   no shot noise and no hardware noise. Shot noise in particular would
   interact badly with the small ⟨Z⟩ documented above — a measurement
   of 0.05 needs far more shots to resolve than one of 0.5, so the
   concentration finding has direct consequences for any hardware run.
5. **Beamlet grouping is contiguous within beams.** Groups respect
   gantry-angle boundaries but are otherwise arbitrary subdivisions.
6. **The eval split is 40 patients from one dataset**, all head-and-neck.

---

## Files

| file | contents |
|---|---|
| `final_table.csv` | four arms × both bounds, with full run config |
| `paired_stats.csv` | paired-by-patient deltas, win counts, p-values |
| `depth_ablation.csv` | runs A/B/C/D with circuit diagnostics |
| `concentration.csv` | input_scale sweep at q=8 and q=9 |
