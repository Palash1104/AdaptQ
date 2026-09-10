"""
THE HEADLINE EXPERIMENT.

Sweeps the correction bound and measures, for each bound, how much plan
quality the agent can recover.

This produces the trade-off curve that does not exist in the
literature and that directly answers the question a medical physicist
would actually ask:

    "How much do I have to change my approved plan to get how much
     plan quality back?"

Every other model in the OpenKBP lineage answers "here is a completely
new plan". None of them answer this.

Output
------
    results/correction_sweep.csv
        one row per (method, bound) with improvement, correction
        magnitude actually used, and constraint violations remaining

    results/correction_sweep_summary.txt
        a printable table for your report

Usage
-----
    python sweep_correction_bounds.py
    python sweep_correction_bounds.py --bounds 0.01 0.02 0.05 0.10 0.20
    python sweep_correction_bounds.py --updates 40 --agent quantum
"""

import argparse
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
from okbp_opt_data import list_patients
from correction_env import (
    WarmStartCorrectionEnv,
    NoCorrectionBaseline,
)
from perturbation import AnatomicalDrift
from drl_agent import PPOAgent
from quantum_ppo_agent import QuantumPPOAgent


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument("--bounds", type=float, nargs="+",
                   default=[0.01, 0.02, 0.05, 0.10, 0.20],
                   help="Correction bounds to sweep.")

    p.add_argument("--agent", choices=["both", "classical", "quantum"],
                   default="both")

    p.add_argument("--data-dir", type=str,
                   default="../open-kbp-opt-data/reference-plans")

    p.add_argument("--train-patients", type=int, default=60)
    p.add_argument("--eval-patients", type=int, default=40)

    p.add_argument("--updates", type=int, default=50)
    p.add_argument("--episodes-per-update", type=int, default=8)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=64)

    p.add_argument("--beam-subdivisions", type=int, default=1)
    p.add_argument("--correction-penalty", type=float, default=0.02)
    p.add_argument("--fractions", type=int, default=30)
    p.add_argument("--decision-points", type=int, default=5)

    p.add_argument("--qubits", type=int, default=8)
    p.add_argument("--vqc-layers", type=int, default=3)
    p.add_argument("--learning-rate", type=float, default=3e-3)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", type=str, default="results")

    return p.parse_args()


def build_factory(args, bound, seed):

    def factory(patient_dir):
        return WarmStartCorrectionEnv(
            patient_dir,
            beam_subdivisions=args.beam_subdivisions,
            correction_bound=bound,
            correction_penalty=args.correction_penalty,
            n_fractions=args.fractions,
            decision_points=args.decision_points,
            drift=AnatomicalDrift(seed=seed, n_fractions=args.fractions),
        )

    return factory


def train_quietly(agent, env_factory, train_patients, args):
    """Train without per-update logging; the sweep prints its own."""

    rng = np.random.RandomState(args.seed)

    for _ in range(args.updates):

        batch = collect_batch(
            agent,
            env_factory,
            train_patients,
            episodes_per_batch=args.episodes_per_update,
            rng=rng,
        )

        agent.train(
            states=batch["states"],
            actions=batch["actions"],
            old_log_probs=batch["log_probs"],
            returns=batch["returns"],
            advantages=batch["advantages"],
            epochs=args.ppo_epochs,
            minibatch_size=args.minibatch_size,
        )

    return agent


def row_from(results, method, bound, params=None, seconds=None):

    improvements = [r["improvement"] for r in results]
    corrections = [r["correction_magnitude"] for r in results]

    return {
        "method": method,
        "correction_bound": bound,
        "mean_improvement": float(np.mean(improvements)),
        "std_improvement": float(np.std(improvements, ddof=1)),
        "mean_correction_used": float(np.mean(corrections)),
        "correction_efficiency": (
            float(np.mean(improvements)) / max(np.mean(corrections), 1e-6)
        ),
        "mean_initial_violations": float(
            np.mean([r["initial_violations"] for r in results])
        ),
        "mean_final_violations": float(
            np.mean([r["final_violations"] for r in results])
        ),
        "n_patients": len(results),
        "params": params,
        "train_seconds": seconds,
    }


def main():

    args = parse_args()
    set_seeds(args.seed)

    project_dir = Path(__file__).resolve().parent
    data_dir = (project_dir / args.data_dir).resolve()

    outdir = project_dir / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        raise SystemExit(f"Data directory not found: {data_dir}")

    all_patients = list_patients(data_dir)

    train_patients = all_patients[:args.train_patients]
    eval_patients = all_patients[
        args.train_patients:args.train_patients + args.eval_patients
    ]

    print(f"Train: {len(train_patients)}   "
          f"Eval (held out): {len(eval_patients)}")
    print(f"Sweeping bounds: {args.bounds}")

    rows = []

    for bound in args.bounds:

        print("\n" + "=" * 72)
        print(f"CORRECTION BOUND: +/-{bound:.1%}")
        print("=" * 72)

        env_factory = build_factory(args, bound, args.seed)

        probe = env_factory(train_patients[0])
        probe.reset()
        state_dim = probe.state_dim
        action_dim = probe.action_dim

        # ---- do-nothing baseline (bound-independent, but recorded
        #      per bound so the curve has a flat reference line) ----

        baseline = NoCorrectionBaseline(action_dim)
        res = evaluate_agent(baseline, env_factory, eval_patients)
        rows.append(row_from(res, "no_correction", bound))

        print(f"  no_correction  improvement "
              f"{rows[-1]['mean_improvement']:+7.3f}")

        # ---- classical ----

        if args.agent in ("both", "classical"):

            set_seeds(args.seed)
            start = time.time()

            agent = PPOAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                learning_rate=args.learning_rate,
                seed=args.seed,
            )

            train_quietly(agent, env_factory, train_patients, args)

            res = evaluate_agent(agent, env_factory, eval_patients)

            rows.append(row_from(
                res, "classical", bound,
                params=count_trainable_params(agent),
                seconds=time.time() - start,
            ))

            print(f"  classical      improvement "
                  f"{rows[-1]['mean_improvement']:+7.3f}   "
                  f"used {rows[-1]['mean_correction_used']:.4f}")

        # ---- quantum ----

        if args.agent in ("both", "quantum"):

            set_seeds(args.seed)
            start = time.time()

            agent = QuantumPPOAgent(
                state_dim=state_dim,
                quantum_dim=args.qubits,
                action_dim=action_dim,
                n_layers=args.vqc_layers,
                learning_rate=args.learning_rate,
                seed=args.seed,
            )

            train_quietly(agent, env_factory, train_patients, args)

            res = evaluate_agent(agent, env_factory, eval_patients)

            rows.append(row_from(
                res, "quantum", bound,
                params=count_trainable_params(agent),
                seconds=time.time() - start,
            ))

            print(f"  quantum        improvement "
                  f"{rows[-1]['mean_improvement']:+7.3f}   "
                  f"used {rows[-1]['mean_correction_used']:.4f}")

    # ------------------------------------------------------
    # Save
    # ------------------------------------------------------

    df = pd.DataFrame(rows)

    csv_path = outdir / "correction_sweep.csv"
    df.to_csv(csv_path, index=False)

    # printable pivot for the report
    pivot = df.pivot_table(
        index="correction_bound",
        columns="method",
        values="mean_improvement",
    )

    txt_path = outdir / "correction_sweep_summary.txt"

    with open(txt_path, "w") as f:
        f.write("PLAN QUALITY RECOVERED vs CORRECTION BOUND ALLOWED\n")
        f.write("=" * 60 + "\n\n")
        f.write(pivot.to_string())
        f.write("\n\n")
        f.write("Correction efficiency "
                "(quality recovered per unit correction)\n")
        f.write("-" * 60 + "\n")
        f.write(
            df.pivot_table(
                index="correction_bound",
                columns="method",
                values="correction_efficiency",
            ).to_string()
        )
        f.write("\n")

    print("\n" + "=" * 72)
    print("TRADE-OFF CURVE: plan quality recovered vs bound allowed")
    print("=" * 72)
    print(pivot.to_string())

    print(f"\nSaved:\n  {csv_path}\n  {txt_path}")
    print(
        "\nPlot mean_improvement against correction_bound, one line "
        "per method.\nThat figure is your headline result."
    )


if __name__ == "__main__":
    main()
