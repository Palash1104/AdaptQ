# AdaptQ

Reinforcement learning that makes small, bounded corrections to an approved
radiotherapy plan as the patient's anatomy changes during treatment. It compares
a quantum policy with a classical one of similar size.

A head-and-neck radiotherapy course here runs for 30 sessions (fractions). Over
those weeks organs shrink and shift, so the plan approved on day one slowly stops
fitting the patient. Most machine-learning work on this kind of data predicts a
new plan from scratch. AdaptQ asks a narrower question: **what is the smallest
change to the approved plan that wins back the lost quality?**

> Research code. Anatomy changes are simulated and the quantum circuit runs on a
> noiseless simulator. Not for clinical use.

## Results

Mean change in plan quality over the course, on 40 held-out patients. Zero means
the plan ended as good as it started, and higher is better. The bound is the most
any beam may move from the approved plan.

| Method | Bound ±5% | Bound ±20% |
|---|---|---|
| No correction | −2.65 | −2.68 |
| Greedy heuristic | **−1.74** | 0.00 |
| Classical PPO | −2.72 | **+0.21** |
| Quantum PPO | −2.20 | −0.07 |

- **At ±20%, all three methods recover almost all of the lost quality.** Classical
  PPO finishes slightly ahead of quantum PPO (quantum wins on 12 of 40 patients,
  p = 0.034).
- **At ±5%, the greedy heuristic is best.** Quantum beats classical there, but only
  because classical PPO does no better than making no correction.
- **There is no quantum advantage here.** The useful quantum result is a diagnosis:
  starting the input encoding scale at π pushed the circuit's outputs towards zero,
  so the agent barely acted. Starting it at 0.75 fixed that.

These come from one training seed. A second run at ±20% gave quantum −0.54 and
classical +0.08, so the size of the gap is uncertain. Every method that acts also
*raises* the number of violated dose limits (from 3.05 to between 3.6 and 4.2 at
±20%), even while the overall score improves.

![Plan quality recovered during training, classical and quantum PPO](adaptq/results_final/sample_efficiency.png)

The full analysis is in [FINDINGS.md](adaptq/results_final/FINDINGS.md).

## How it works

1. **Start from an approved plan.** Beam weights `w` are fitted to each patient's
   reference dose. Dose is always `D @ w`, where `D` is the patient's dose influence
   matrix and `w` is never negative.
2. **Let the anatomy drift.** Organs move and shrink through the dose field, scaled
   to dose rises reported in the literature.
3. **Correct at 5 decision points.** The agent sees dose statistics for 10
   structures and scales each of the 9 beams, within the bound.
4. **Reward** is the plan quality gained, minus a small penalty for the size of the
   correction.

The two agents share the same training code, critic and PPO settings. Only the
middle of the policy differs:

| | Classical PPO | Quantum PPO |
|---|---|---|
| Policy body | Dense layer, 16 units | 9-qubit, 3-layer variational circuit (PennyLane) |
| Policy parameters | 6,434 | 5,854 |

## Setup

Developed on Python 3.10.

```bash
git clone https://github.com/Palash1104/AdaptQ.git
cd AdaptQ
pip install tensorflow "pennylane<0.44" numpy pandas scipy

# only for the demo app
pip install streamlit matplotlib plotly
```

PennyLane dropped TensorFlow support in 0.44, so keep the version pin.

**Data.** Download `reference-plans` from
[OpenKBP-Opt](https://github.com/ababier/open-kbp-opt) (the download with
`paper-predictions` is 10.19 GB) and place it here:

```
AdaptQ/
├── adaptq/
└── open-kbp-opt-data/
    └── reference-plans/
        ├── pt_241/
        └── ...
```

The first time a patient is loaded, its starting beam weights are fitted and cached.
Each loaded patient takes up to about 300 MB of memory.

## Run

Run everything from the `adaptq/` folder.

```bash
cd adaptq

# quick check on a few patients
python train_agents.py --train-patients 4 --eval-patients 3 --updates 3 --outdir results_smoke

# settings behind the ±20% column above
python train_agents.py --correction-bound 0.20 --updates 60 --qubits 9 --vqc-layers 3 \
    --init-input-scale 0.75 --init-output-scale 3.0 --outdir results_b020

# see what drives the quality loss for one patient
python diagnose.py --patient pt_241

# interactive demo: step through a course and accept or reject each correction
streamlit run demo_app.py
```

- **Pass the settings explicitly.** The script defaults (8 qubits, encoding scale π)
  are not the ones behind the published results.
- **Training overwrites `models/`**, whatever `--outdir` is. Back up the saved
  weights first if you want to keep them.

## Repository layout

Everything is in [`adaptq/`](adaptq).

| Path | What it is |
|---|---|
| `correction_env.py` | The correction environment, plus the no-correction and greedy baselines |
| `perturbation.py` | Simulated anatomy drift |
| `okbp_opt_data.py` | Data loading, beam grouping and beam-weight fitting |
| `quantum_ppo_agent.py`, `drl_agent.py` | Quantum and classical PPO agents |
| `common.py` | Rollouts, advantage estimation and evaluation, shared by both agents |
| `train_agents.py` | Trains and scores all four methods |
| `sweep_correction_bounds.py` | Sweeps the correction bound |
| `evaluate_saved.py` | Scores saved weights without training (see known issues) |
| `diagnose.py` | Per-structure breakdown for one patient |
| `demo_app.py`, `demo_anatomy.py`, `demo_helpers.py` | Streamlit demo |
| `models/` | Saved weights for both agents |
| `results_final/` | Final tables, per-patient scores and analysis. **Use this one** |
| `results/` | Mostly earlier, smaller runs |

More detail on the data checks and design choices is in
[`adaptq/README.md`](adaptq/README.md).

## Limitations

- One training seed, so differences between methods are not established across seeds.
- Anatomy drift is simulated. The dataset has one planning CT per patient.
- The starting beam weights are fitted to the reference dose, not taken from the
  delivered plan.
- No shot noise or hardware noise.
- All patients are head-and-neck cases from one dataset.

## Known issues

- `evaluate_saved.py` currently stops with a `TypeError`: it passes
  `n_beamlet_groups`, which the environment no longer accepts.
- `sweep_correction_bounds.py` has no option for the encoding scale, so its quantum
  agent starts at π, the setting that made it barely act. No sweep results are
  included yet.

## Data credit

The patient data is from OpenKBP-Opt: A. Babier et al.,
[OpenKBP-Opt: An international and reproducible evaluation of 76 knowledge-based planning pipelines](https://iopscience.iop.org/article/10.1088/1361-6560/ac8044),
*Physics in Medicine and Biology* 67, 185012 (2022).
