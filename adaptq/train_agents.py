"""
Train and compare agents on the AdaptQ warm-start correction task.

Runs, under one identical budget and seed:
  - NoCorrection baseline    (current clinical practice: do nothing)
  - Greedy heuristic         (non-learning classical alternative)
  - Classical PPO
  - Quantum PPO

The NoCorrection baseline is the most important number in the whole
project. If the learned agents do not beat "deliver the approved plan
unchanged for 30 fractions", nothing else matters.

Usage
-----
    python train_agents.py
    python train_agents.py --agent quantum --qubits 10
    python train_agents.py --correction-bound 0.10 --updates 120
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    set_seeds,
    collect_batch,
    evaluate_agent,
    count_trainable_params,
)
import okbp_opt_data
from okbp_opt_data import list_patients
from correction_env import (
    WarmStartCorrectionEnv,
    NoCorrectionBaseline,
    GreedyCorrectionBaseline,
)
from perturbation import AnatomicalDrift
from drl_agent import PPOAgent
from quantum_ppo_agent import QuantumPPOAgent


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument("--agent", choices=["both", "classical", "quantum"],
                   default="both")

    p.add_argument("--data-dir", type=str,
                   default="../open-kbp-opt-data/reference-plans")

    p.add_argument("--train-patients", type=int, default=60)
    p.add_argument("--eval-patients", type=int, default=40)

    p.add_argument("--updates", type=int, default=80)
    p.add_argument("--episodes-per-update", type=int, default=8)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=64)

    # --- environment ---
    p.add_argument("--beam-subdivisions", type=int, default=1)
    p.add_argument("--correction-bound", type=float, default=0.05)
    p.add_argument("--correction-penalty", type=float, default=0.02)
    p.add_argument("--fractions", type=int, default=30)
    p.add_argument("--decision-points", type=int, default=5)

    # --- model ---
    p.add_argument("--qubits", type=int, default=8)
    p.add_argument("--vqc-layers", type=int, default=3)
    p.add_argument("--no-reuploading", action="store_true")
    p.add_argument("--init-input-scale", type=float, default=None,
                   help="encoding angle scale (default pi; ~0.75 keeps "
                        "<Z> out of the concentrated regime)")
    p.add_argument("--init-output-scale", type=float, default=1.0)
    p.add_argument("--vqc-learning-rate", type=float, default=None,
                   help="separate, usually larger LR for the circuit "
                        "parameters")
    p.add_argument("--entanglement", choices=["ring", "linear", "none"],
                   default="ring",
                   help="VQC entangling layer topology (default: ring)")
    p.add_argument("--clamp-input-scale", action="store_true",
                   help="hard-clamp |input_scale| to its init value")
    p.add_argument("--cache-limit", type=int, default=None,
                   help="patients held in the loader cache (~170 MB each); "
                        "raise it when evaluating many patients repeatedly")
    p.add_argument("--init-log-std", type=float, default=-0.7)
    p.add_argument("--entropy-coeff", type=float, default=0.01)
    p.add_argument("--learning-rate", type=float, default=3e-3)

    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-subset", type=int, default=15)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", type=str, default="results")

    return p.parse_args()


def make_env_factory(args, seed):
    """Build a factory that constructs the environment for a patient."""

    def factory(patient_dir):
        return WarmStartCorrectionEnv(
            patient_dir,
            beam_subdivisions=args.beam_subdivisions,
            correction_bound=args.correction_bound,
            correction_penalty=args.correction_penalty,
            n_fractions=args.fractions,
            decision_points=args.decision_points,
            drift=AnatomicalDrift(seed=seed, n_fractions=args.fractions),
        )

    return factory


def train_agent(agent, label, env_factory, train_patients,
                eval_patients, args):

    print("\n" + "=" * 72)
    print(f"TRAINING: {label}")
    print("=" * 72)
    print(f"Trainable actor parameters: "
          f"{count_trainable_params(agent):,}")

    rng = np.random.RandomState(args.seed)

    history = []
    transitions = 0
    start = time.time()

    eval_subset = eval_patients[:args.eval_subset]

    for update in range(1, args.updates + 1):

        batch = collect_batch(
            agent,
            env_factory,
            train_patients,
            episodes_per_batch=args.episodes_per_update,
            rng=rng,
        )

        transitions += len(batch["states"])

        agent.train(
            states=batch["states"],
            actions=batch["actions"],
            old_log_probs=batch["log_probs"],
            returns=batch["returns"],
            advantages=batch["advantages"],
            epochs=args.ppo_epochs,
            minibatch_size=args.minibatch_size,
        )

        record = {
            "update": update,
            "transitions": transitions,
            "train_reward": batch["mean_episode_reward"],
            "train_improvement": batch["mean_improvement"],
            "train_correction": batch["mean_correction"],
            "train_violations": batch["mean_violations"],
            "elapsed_seconds": time.time() - start,
        }

        if hasattr(agent, "vqc_gradient_norm"):
            record["vqc_grad_norm"] = agent.vqc_gradient_norm()

        # Policy-path instrumentation: where does the signal die?
        if hasattr(agent, "diagnostics"):
            record.update(agent.diagnostics(batch["states"]))
            print(
                f"    [diag] |action| {record['mean_abs_action']:.4f}"
                f" | <Z> {record['mean_abs_z']:.4f}"
                f" (sd {record['std_z']:.4f})"
                f" | <Z>*os {record['mean_abs_z_scaled']:.4f}"
                f" | os {record['output_scale_mean']:+.3f}"
                f" | log_std {record['log_std_mean']:+.3f}"
                f" | g_vqc {record['vqc_grad_norm']:.2e}"
                f" | g_cls {record['classical_grad_norm']:.2e}"
            )

        if update % args.eval_every == 0 or update == args.updates:

            results = evaluate_agent(agent, env_factory, eval_subset)

            record["eval_improvement"] = float(
                np.mean([r["improvement"] for r in results])
            )
            record["eval_correction"] = float(
                np.mean([r["correction_magnitude"] for r in results])
            )
            record["eval_violations"] = float(
                np.mean([r["final_violations"] for r in results])
            )

            grad_note = (
                f" | vqc grad {record['vqc_grad_norm']:.2e}"
                if "vqc_grad_norm" in record else ""
            )

            print(
                f"[{label}] upd {update:3d} | trans {transitions:6d} | "
                f"eval improvement {record['eval_improvement']:+7.3f} | "
                f"correction {record['eval_correction']:.4f} | "
                f"violations {record['eval_violations']:.2f}"
                + grad_note
            )

        else:
            print(
                f"[{label}] upd {update:3d} | trans {transitions:6d} | "
                f"train reward {batch['mean_episode_reward']:+7.3f}"
            )

        history.append(record)

    return pd.DataFrame(history)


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
        "mean_initial_violations": float(
            np.mean([r["initial_violations"] for r in results])
        ),
    }


def main():

    args = parse_args()
    set_seeds(args.seed)

    if args.cache_limit is not None:
        okbp_opt_data.set_cache_limit(args.cache_limit)

    project_dir = Path(__file__).resolve().parent
    data_dir = (project_dir / args.data_dir).resolve()

    outdir = project_dir / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    models_dir = project_dir / "models"
    models_dir.mkdir(exist_ok=True)

    if not data_dir.exists():
        raise SystemExit(
            f"Data directory not found: {data_dir}\n"
            f"Download OpenKBP-Opt reference-plans and point "
            f"--data-dir at it."
        )

    all_patients = list_patients(data_dir)

    train_patients = all_patients[:args.train_patients]
    eval_patients = all_patients[
        args.train_patients:args.train_patients + args.eval_patients
    ]

    if not eval_patients:
        raise SystemExit(
            "No held-out patients left. Reduce --train-patients."
        )

    print(f"Train patients: {len(train_patients)}")
    print(f"Eval patients:  {len(eval_patients)}  (held out)")
    print(f"Correction bound: +/-{args.correction_bound:.1%}")

    env_factory = make_env_factory(args, args.seed)

    probe = env_factory(train_patients[0])
    probe.reset()

    state_dim = probe.state_dim
    action_dim = probe.action_dim

    print(f"State dim: {state_dim}   Action dim: {action_dim}")

    summaries = {}

    # ------------------------------------------------------
    # Non-learning baselines
    # ------------------------------------------------------

    print("\n" + "=" * 72)
    print("BASELINES")
    print("=" * 72)

    no_corr = NoCorrectionBaseline(action_dim)
    res = evaluate_agent(no_corr, env_factory, eval_patients)
    pd.DataFrame(res).to_csv(
        outdir / "baseline_nocorrection_eval.csv", index=False
    )
    summaries["no_correction"] = summarise(res)
    print(f"NoCorrection  improvement "
          f"{summaries['no_correction']['mean_improvement']:+.4f}")

    greedy_res = []
    for patient in eval_patients:
        env = env_factory(patient)
        greedy = GreedyCorrectionBaseline(env)
        state = env.reset()
        init_obj = env.treatment_objective()
        init_viol = env.constraint_violations()
        done = False
        while not done:
            state, _, done = env.step(greedy.predict_action(state))
        greedy_res.append({
            "patient": Path(patient).name,
            "initial_objective": init_obj,
            "final_objective": env.treatment_objective(),
            "improvement": env.treatment_objective() - init_obj,
            "correction_magnitude": env.correction_magnitude(),
            "initial_violations": init_viol,
            "final_violations": env.constraint_violations(),
        })

    pd.DataFrame(greedy_res).to_csv(
        outdir / "baseline_greedy_eval.csv", index=False
    )
    summaries["greedy"] = summarise(greedy_res)
    print(f"Greedy        improvement "
          f"{summaries['greedy']['mean_improvement']:+.4f}")

    # ------------------------------------------------------
    # Classical PPO
    # ------------------------------------------------------

    if args.agent in ("both", "classical"):

        set_seeds(args.seed)

        classical = PPOAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            learning_rate=args.learning_rate,
            seed=args.seed,
        )

        hist = train_agent(
            classical, "classical", env_factory,
            train_patients, eval_patients, args,
        )
        hist.to_csv(outdir / "classical_history.csv", index=False)

        res = evaluate_agent(classical, env_factory, eval_patients)
        pd.DataFrame(res).to_csv(
            outdir / "classical_final_eval.csv", index=False
        )

        classical.save(models_dir, prefix="classical")

        s = summarise(res)
        s["params"] = count_trainable_params(classical)
        summaries["classical"] = s

    # ------------------------------------------------------
    # Quantum PPO
    # ------------------------------------------------------

    if args.agent in ("both", "quantum"):

        set_seeds(args.seed)

        quantum = QuantumPPOAgent(
            state_dim=state_dim,
            quantum_dim=args.qubits,
            action_dim=action_dim,
            n_layers=args.vqc_layers,
            learning_rate=args.learning_rate,
            data_reuploading=not args.no_reuploading,
            init_input_scale=(
                np.pi if args.init_input_scale is None
                else args.init_input_scale
            ),
            init_output_scale=args.init_output_scale,
            vqc_learning_rate=args.vqc_learning_rate,
            entanglement=args.entanglement,
            clamp_input_scale=args.clamp_input_scale,
            init_log_std=args.init_log_std,
            entropy_coeff=args.entropy_coeff,
            seed=args.seed,
        )

        hist = train_agent(
            quantum, "quantum", env_factory,
            train_patients, eval_patients, args,
        )
        hist.to_csv(outdir / "quantum_history.csv", index=False)

        res = evaluate_agent(quantum, env_factory, eval_patients)
        pd.DataFrame(res).to_csv(
            outdir / "quantum_final_eval.csv", index=False
        )

        quantum.save(models_dir, prefix="quantum")

        s = summarise(res)
        s["params"] = count_trainable_params(quantum)
        s["qubits"] = args.qubits
        summaries["quantum"] = s

    # ------------------------------------------------------
    # Summary
    # ------------------------------------------------------

    summaries["config"] = vars(args)

    with open(outdir / "summary.json", "w") as f:
        json.dump(summaries, f, indent=2, default=str)

    print("\n" + "=" * 72)
    print("SUMMARY  (held-out patients)")
    print("=" * 72)
    print(f"{'method':<16}{'improvement':>14}{'correction':>13}"
          f"{'violations':>13}")

    for key in ("no_correction", "greedy", "classical", "quantum"):
        if key not in summaries:
            continue
        s = summaries[key]
        print(
            f"{key:<16}"
            f"{s['mean_improvement']:>+14.4f}"
            f"{s['mean_correction']:>13.4f}"
            f"{s['mean_final_violations']:>13.2f}"
        )

    print(f"\nResults written to: {outdir}")


if __name__ == "__main__":
    main()
