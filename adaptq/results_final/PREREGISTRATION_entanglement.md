# Pre-registration — does encoding re-concentration cause the early sample-efficiency deficit?

**Written 2026-09-10T18:15:41Z, before any arm of this experiment was run.**
This file is frozen. It is not edited after results arrive. (No VCS in this
project — freezing is by convention, and the timestamp above predates the
first training launch.)

---

## Motivating observation

In the bound-0.20 comparison (q=9, L=3, input_scale 0.75, output_scale 3.0,
seed 42), the quantum agent trails classical PPO at **every** evaluation
checkpoint, and the gap is **widest at the first**:

| transitions | classical | quantum | gap |
|---|---|---|---|
| 400 | 43.3% | 8.6% | **1.083** |
| 800 | 61.8% | 42.4% | 0.608 |
| 1200 | 79.2% | 45.9% | 1.039 |
| 1600 | 76.9% | 54.8% | 0.689 |
| 2000 | 87.0% | 74.0% | 0.407 |
| 2400 | 100.8% | 86.3% | 0.451 |

(% = fraction of total degradation recovered, against no_correction = −3.1212
on the 15-patient eval subset used for those in-training checkpoints.)

Final-segment slopes are near-identical (classical +13.7, quantum +12.3
percentage points per 400 transitions), so quantum is not converging to a
worse policy — it is trailing roughly 400–800 transitions behind.

Over that same early window, the circuit's measurement signal collapses:
⟨Z⟩ falls from **0.289 at update 1 to ~0.10 by update 10–20**, while
`mean_abs_angle` climbs 0.381 → 0.562. The projection learns to push encoding
angles back toward the concentrated regime that the `init_input_scale` fix was
introduced to escape.

---

## Hypothesis

**The quantum agent's sample-efficiency deficit is caused by encoding
re-concentration during early training, not by a capacity limit of the
variational policy.**

The circuit is not fundamentally less able to represent a good correction
policy at this scale. It spends its first ~1000 transitions with a measurement
signal that is collapsing underneath the action head, and only starts learning
efficiently once the head has adapted to the smaller ⟨Z⟩.

## Prediction

Interventions that resist concentration will **narrow the gap specifically at
the first evaluation checkpoint (400 transitions)**, rather than shifting the
whole curve uniformly.

Concretely, for at least one of the three interventions:

1. The gap versus classical at 400 transitions shrinks substantially from the
   baseline arm's gap.
2. The improvement at 400 transitions is disproportionate — the gap reduction
   at 400 is larger than the gap reduction at 2400.
3. ⟨Z⟩ at update 10–20 stays materially above the baseline arm's ~0.10.

Final-checkpoint performance may or may not improve. **This experiment is not
about whether quantum ends higher.** A run that starts faster and finishes at
the same place still confirms the hypothesis.

## What would falsify this

- **⟨Z⟩ held stable but the early gap persists unchanged.** If an intervention
  keeps ⟨Z⟩ high through early training and the 400-transition gap is
  essentially the same as baseline, concentration is not the cause, and the
  deficit is a genuine capacity or optimisation limit.
- **The whole curve shifts uniformly.** If an intervention improves every
  checkpoint by a similar amount, then something other than early dynamics is
  responsible — the intervention changed the achievable policy class, not the
  early trajectory.
- **Interventions that raise ⟨Z⟩ make things worse.** Would suggest the
  entanglement destroyed by the intervention was doing useful work, and that
  concentration is a cost the circuit was correctly paying.

## Interventions

| arm | flag | rationale |
|---|---|---|
| `baseline` | none (ring entanglement) | current config, unchanged control |
| `linear` | `--entanglement linear` | open chain, one fewer CNOT, less scrambling |
| `none` | `--entanglement none` | no entanglement — ⟨Z⟩ should stay high; also the strongest test, since it removes the circuit's entangling capacity entirely |
| `clamp` | `--clamp-input-scale` | hard-clamp the trainable encoding scale so it cannot drift back up |

The `none` arm is deliberately double-edged: it is the cleanest way to hold
⟨Z⟩ high, and simultaneously the arm most likely to lose expressivity. If it
starts fast and finishes poorly, that is informative in both directions.

## Method, fixed in advance

- Bound 0.20, penalty 0.02, L=3, q=9, `init_input_scale` 0.75,
  `init_output_scale` 3.0, 60 updates, seed 42.
- `--eval-every 5` on the **full 40-patient held-out set**, halving the
  checkpoint bracket to 200 transitions.
- **Classical will be re-run once** at these same settings. The existing
  classical curve used a 15-patient subset every 10 updates and is therefore
  not comparable; the gap numbers this experiment turns on require a matched
  evaluation. It is re-run unchanged — no tuning.
- `body_dim=16`, the environment, and the drift model are untouched.
- No tuning beyond the flags in the table above.

## Known limitations, acknowledged before seeing results

- **Single seed (42).** This cannot establish the mechanism, only support or
  refute it. A confirmed prediction here justifies a multi-seed run; it does
  not substitute for one.
- Checkpoint resolution is 200 transitions even after the `--eval-every 5`
  change, so "the first checkpoint" is still a bracket.
- The three interventions are confounded with each other in the sense that
  `none` and `linear` change the circuit's expressivity as well as its
  concentration. Only `clamp` isolates concentration without touching
  topology, so **`clamp` is the primary test**; `linear` and `none` are
  supporting evidence that trades cleanliness for effect size.
