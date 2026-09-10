"""
Shared training utilities for AdaptQ.

Both the classical and quantum agents use exactly the same rollout
collection, advantage estimation, evaluation and seeding code, so any
difference between them is attributable to the policy body and not to
the training harness.

Environments are supplied as a factory callable, so the same harness
drives the warm-start correction environment, the baselines, and any
future environment without modification.
"""

import random
from pathlib import Path

import numpy as np
import tensorflow as tf


# ==========================================================
# Reproducibility
# ==========================================================

def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ==========================================================
# Generalised Advantage Estimation
# ==========================================================

def compute_gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    """
    Standard GAE(lambda).

    The original code used returns - values with no bootstrapping and
    no lambda, which is a high-variance estimator. This is the usual
    PPO choice and materially reduces gradient noise.
    """

    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)

    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)

    gae = 0.0
    next_value = last_value

    for t in reversed(range(n)):

        non_terminal = 1.0 - dones[t]

        delta = (
            rewards[t]
            + gamma * next_value * non_terminal
            - values[t]
        )

        gae = delta + gamma * lam * non_terminal * gae
        advantages[t] = gae

        next_value = values[t]

    returns = advantages + values

    return advantages, returns


# ==========================================================
# Rollout collection
# ==========================================================

def collect_episode(agent, env):
    """
    Run one episode. Returns transitions plus episode-level clinical
    outcomes.
    """

    state = env.reset()
    initial_objective = env.treatment_objective()

    states, actions, rewards, log_probs, values, dones = (
        [], [], [], [], [], []
    )

    done = False

    while not done:

        action, value, log_prob = agent.get_action(state)

        next_state, reward, done = env.step(action)

        states.append(state)
        actions.append(action)
        rewards.append(reward)
        log_probs.append(log_prob)
        values.append(value)
        dones.append(float(done))

        state = next_state

    last_value = 0.0 if dones[-1] else agent.predict_value(state)

    return {
        "states": np.asarray(states, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.float32),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "log_probs": np.asarray(log_probs, dtype=np.float32),
        "values": np.asarray(values, dtype=np.float32),
        "dones": np.asarray(dones, dtype=np.float32),
        "last_value": float(last_value),
        "initial_objective": initial_objective,
        "final_objective": env.treatment_objective(),
        "correction_magnitude": env.correction_magnitude(),
        "violations": env.constraint_violations(),
    }


def collect_batch(
    agent,
    env_factory,
    patients,
    episodes_per_batch=8,
    rng=None,
):
    """
    Collect several episodes across randomly sampled patients and
    concatenate them into one PPO update batch.
    """

    if rng is None:
        rng = np.random

    parts = {
        "states": [],
        "actions": [],
        "log_probs": [],
        "advantages": [],
        "returns": [],
    }

    episode_rewards = []
    improvements = []
    corrections = []
    violations = []

    for _ in range(episodes_per_batch):

        patient = patients[rng.randint(len(patients))]
        env = env_factory(patient)

        rollout = collect_episode(agent, env)

        advantages, returns = compute_gae(
            rollout["rewards"],
            rollout["values"],
            rollout["dones"],
            rollout["last_value"],
            gamma=agent.gamma,
            lam=getattr(agent, "gae_lambda", 0.95),
        )

        parts["states"].append(rollout["states"])
        parts["actions"].append(rollout["actions"])
        parts["log_probs"].append(rollout["log_probs"])
        parts["advantages"].append(advantages)
        parts["returns"].append(returns)

        episode_rewards.append(float(np.sum(rollout["rewards"])))

        improvements.append(
            rollout["final_objective"] - rollout["initial_objective"]
        )

        corrections.append(rollout["correction_magnitude"])
        violations.append(rollout["violations"])

    batch = {k: np.concatenate(v, axis=0) for k, v in parts.items()}

    batch["mean_episode_reward"] = float(np.mean(episode_rewards))
    batch["mean_improvement"] = float(np.mean(improvements))
    batch["mean_correction"] = float(np.mean(corrections))
    batch["mean_violations"] = float(np.mean(violations))

    return batch


# ==========================================================
# Deterministic evaluation
# ==========================================================

def evaluate_agent(agent, env_factory, patients, verbose=False):
    """
    Run the deterministic policy (mean action, no exploration noise)
    on each patient.

    Records the three numbers that matter clinically:
      improvement            plan quality recovered
      correction_magnitude   how much the approved plan was changed
      violations             clinical constraints still broken
    """

    results = []

    for patient in patients:

        env = env_factory(patient)

        state = env.reset()
        initial_objective = env.treatment_objective()
        initial_violations = env.constraint_violations()

        done = False

        while not done:
            action = agent.predict_action(state)
            state, _, done = env.step(action)

        results.append(
            {
                "patient": Path(patient).name,
                "initial_objective": initial_objective,
                "final_objective": env.treatment_objective(),
                "improvement":
                    env.treatment_objective() - initial_objective,
                "correction_magnitude": env.correction_magnitude(),
                "initial_violations": initial_violations,
                "final_violations": env.constraint_violations(),
            }
        )

        if verbose:
            r = results[-1]
            print(
                f"  {r['patient']}: "
                f"improvement {r['improvement']:+.3f}  "
                f"correction {r['correction_magnitude']:.4f}  "
                f"violations {r['initial_violations']}"
                f"->{r['final_violations']}"
            )

    return results


# ==========================================================
# Parameter counting (for fair comparison)
# ==========================================================

def count_trainable_params(agent):
    """Total trainable scalars in an agent's actor path."""

    if not hasattr(agent, "actor_variables"):
        return 0

    return int(
        sum(np.prod(v.shape) for v in agent.actor_variables())
    )
