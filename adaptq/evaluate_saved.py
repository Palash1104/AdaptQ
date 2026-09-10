"""
Evaluate SAVED agents on held-out patients -- no training.

train_agents.py always trains before it evaluates. This script loads
the checkpoints it wrote to models/ and scores them, so you can test a
trained policy without paying for training again.

It always scores the two non-learning baselines alongside, because a
learned agent's number is meaningless on its own: the question is
whether it beats "deliver the approved plan unchanged" (no_correction)
and the greedy heuristic.

Usage
-----
    # score whatever is in models/ on the held-out split
    python evaluate_saved.py

    # only the classical agent, on more patients
    python evaluate_saved.py --agent classical --eval-patients 20

    # a checkpoint trained with a different circuit
    python evaluate_saved.py --agent quantum --qubits 10 --vqc-layers 4

The environment settings MUST match those used at training time --
correction bound, beamlet groups, fractions and decision points all
change the task. Mismatched --qubits or --vqc-layers will fail loudly
when the saved weights do not fit the circuit.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import okbp_opt_data
from common import set_seeds, evaluate_agent
from okbp_opt_data import list_patients
from correction_env import (
    WarmStartCorrectionEnv,
    NoCorrectionBaseline,
    GreedyCorrectionBaseline,
)
from perturbation import AnatomicalDrift


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument("--agent", choices=["both", "classical", "quantum"],
                   default="both")

    p.add_argument("--data-dir", type=str,
                   default="../open-kbp-opt-data/reference-plans")
    p.add_argument("--models-dir", type=str, default="models")
    p.add_argument("--outdir", type=str, default="results")

    # Held-out split. Must match training so you do not score the
    # agent on patients it trained on.
    p.add_argument("--train-patients", type=int, default=60,
                   help="how many leading patients were used for "
                        "training (they are skipped here)")
    p.add_argument("--eval-patients", type=int, default=40)

    # --- environment (must match training) ---
    p.add_argument("--beamlet-groups", type=int, default=12)
    p.add_argument("--correction-bound", type=float, default=0.05)
    p.add_argument("--correction-penalty", type=float, default=0.5)
    p.add_argument("--fractions", type=int, default=30)
    p.add_argument("--decision-points", type=int, default=5)

    # --- circuit shape (must match the saved quantum checkpoint) ---
    p.add_argument("--qubits", type=int, default=8)
    p.add_argument("--vqc-layers", type=int, default=3)

    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--max-cached-patients", type=int, default=8,
                   help="influence matrices are ~200-300 MB each; the "
                        "loader cache is flushed past this many")

    return p.parse_args()


def make_env_factory(args, seed, budget):
    """
    Build the environment for one patient.

    `budget` bounds how many influence matrices stay resident. Without
    it, scoring 40 patients would hold roughly 8 GB of sparse matrices
    in memory at once.
    """

    def factory(patient_dir):

        if len(okbp_opt_data._CACHE) >= budget:
            okbp_opt_data.clear_cache()

        return WarmStartCorrectionEnv(
            patient_dir,
            n_beamlet_groups=args.beamlet_groups,
            correction_bound=args.correction_bound,
            correction_penalty=args.correction_penalty,
            n_fractions=args.fractions,
            decision_points=args.decision_points,
            drift=AnatomicalDrift(seed=seed),
        )

    return factory


def summarise(results):
    return {
        "mean_improvement": float(
            np.mean([r["improvement"] for r in results])
        ),
        "std_improvement": float(
            np.std([r["improvement"] for r in results], ddof=1)
        ),
        "mean_correction": float(
            np.mean([r["correction_magnitude"] for r in results])
        ),
        "mean_final_violations": float(
            np.mean([r["final_violations"] for r in results])
        ),
    }


def evaluate_greedy(env_factory, patients):
    """
    The greedy heuristic reads the live environment, so it cannot go
    through evaluate_agent's agent interface.
    """

    results = []

    for patient in patients:

        env = env_factory(patient)
        greedy = GreedyCorrectionBaseline(env)

        state = env.reset()
        initial_objective = env.treatment_objective()
        initial_violations = env.constraint_violations()

        done = False
        while not done:
            state, _, done = env.step(greedy.predict_action(state))

        results.append({
            "patient": Path(patient).name,
            "initial_objective": initial_objective,
            "final_objective": env.treatment_objective(),
            "improvement": env.treatment_objective() - initial_objective,
            "correction_magnitude": env.correction_magnitude(),
            "initial_violations": initial_violations,
            "final_violations": env.constraint_violations(),
        })

    return results


def main():

    args = parse_args()
    set_seeds(args.seed)

    project_dir = Path(__file__).resolve().parent
    data_dir = (project_dir / args.data_dir).resolve()
    models_dir = (project_dir / args.models_dir).resolve()
    outdir = project_dir / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        raise SystemExit(f"Data directory not found: {data_dir}")

    if not models_dir.exists():
        raise SystemExit(
            f"No models directory at {models_dir}. "
            f"Run train_agents.py first."
        )

    all_patients = list_patients(data_dir)

    eval_patients = all_patients[
        args.train_patients:args.train_patients + args.eval_patients
    ]

    if not eval_patients:
        raise SystemExit(
            "No held-out patients left. Reduce --train-patients."
        )

    env_factory = make_env_factory(
        args, args.seed, args.max_cached_patients
    )

    probe = env_factory(eval_patients[0])
    probe.reset()

    state_dim = probe.state_dim
    action_dim = probe.action_dim

    print(f"Held-out patients: {len(eval_patients)} "
          f"({eval_patients[0].name} ... {eval_patients[-1].name})")
    print(f"State dim {state_dim}   Action dim {action_dim}")
    print(f"Correction bound: +/-{args.correction_bound:.1%}")

    summaries = {}

    # ---- baselines (no checkpoint needed) ----
    print("\nscoring no_correction ...")
    res = evaluate_agent(
        NoCorrectionBaseline(action_dim), env_factory, eval_patients
    )
    summaries["no_correction"] = summarise(res)

    print("scoring greedy ...")
    summaries["greedy"] = summarise(
        evaluate_greedy(env_factory, eval_patients)
    )

    # ---- classical checkpoint ----
    if args.agent in ("both", "classical"):

        actor = models_dir / "classical_actor.keras"

        if not actor.exists():
            print(f"skipping classical -- {actor.name} not found")
        else:
            from drl_agent import PPOAgent

            print("scoring classical ...")

            agent = PPOAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                seed=args.seed,
            )
            agent.load(models_dir, prefix="classical")

            res = evaluate_agent(agent, env_factory, eval_patients)
            pd.DataFrame(res).to_csv(
                outdir / "saved_classical_eval.csv", index=False
            )
            summaries["classical"] = summarise(res)

    # ---- quantum checkpoint ----
    if args.agent in ("both", "quantum"):

        vqc = models_dir / "quantum_vqc.npz"

        if not vqc.exists():
            print(f"skipping quantum -- {vqc.name} not found")
        else:
            from quantum_ppo_agent import QuantumPPOAgent

            print("scoring quantum ...")

            agent = QuantumPPOAgent(
                state_dim=state_dim,
                quantum_dim=args.qubits,
                action_dim=action_dim,
                n_layers=args.vqc_layers,
                seed=args.seed,
            )
            agent.load(models_dir, prefix="quantum")

            res = evaluate_agent(agent, env_factory, eval_patients)
            pd.DataFrame(res).to_csv(
                outdir / "saved_quantum_eval.csv", index=False
            )
            summaries["quantum"] = summarise(res)

    # ---- report ----
    print("\n" + "=" * 72)
    print(f"SAVED-MODEL EVALUATION  ({len(eval_patients)} held-out "
          f"patients)")
    print("=" * 72)
    print(f"{'method':<16}{'improvement':>14}{'std':>9}"
          f"{'correction':>13}{'violations':>13}")

    for key in ("no_correction", "greedy", "classical", "quantum"):

        if key not in summaries:
            continue

        s = summaries[key]

        print(
            f"{key:<16}"
            f"{s['mean_improvement']:>+14.4f}"
            f"{s['std_improvement']:>9.3f}"
            f"{s['mean_correction']:>13.4f}"
            f"{s['mean_final_violations']:>13.2f}"
        )

    base = summaries["no_correction"]["mean_improvement"]

    print()
    print("Improvement is the change in plan quality over the course.")
    print("no_correction is negative because untreated drift degrades")
    print("the approved plan. An agent is only useful if it scores")
    print(f"ABOVE no_correction ({base:+.4f}).")

    for key in ("greedy", "classical", "quantum"):
        if key in summaries:
            delta = summaries[key]["mean_improvement"] - base
            verdict = "beats" if delta > 0 else "does NOT beat"
            print(f"  {key:<10} {verdict} no_correction "
                  f"by {delta:+.4f}")


if __name__ == "__main__":
    main()
