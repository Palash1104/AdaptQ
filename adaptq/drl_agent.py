"""
Classical PPO agent for AdaptQ.

Deliberately mirrors QuantumPPOAgent exactly: same API, same critic,
same PPO machinery, same optimiser schedule, same GAE. The ONLY
difference is that the policy body is a small dense network instead of
a variational quantum circuit.

IMPORTANT FOR FAIR COMPARISON
The original classical actor was 128 -> 256 -> 128 -> 10 (about 66k
parameters) while the quantum actor had roughly 1k. A 60x parameter
advantage makes "classical beats quantum" meaningless. hidden_dim
defaults to a size that puts the two within the same order of
magnitude; use match_params_to() to size it automatically.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model


class PPOAgent:

    def __init__(
        self,
        state_dim=53,
        action_dim=10,
        hidden_dim=64,
        body_dim=16,
        learning_rate=3e-3,
        lr_decay_steps=200,
        lr_decay_rate=0.95,
        gamma=0.99,
        gae_lambda=0.95,
        clip_ratio=0.2,
        entropy_coeff=0.01,
        max_grad_norm=0.5,
        init_log_std=-0.7,
        seed=None,
    ):

        if seed is not None:
            tf.random.set_seed(seed)

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.entropy_coeff = entropy_coeff
        self.max_grad_norm = max_grad_norm

        self.last_grad_norms = {}

        # ==================================================
        # ACTOR
        #
        # Mirrors the quantum path structurally:
        #   state -> projection -> [body] -> action head
        # where [body] replaces the VQC.
        # ==================================================

        state_input = layers.Input(shape=(state_dim,), name="state")

        x = layers.Dense(
            hidden_dim,
            activation="tanh",
            name="projection_hidden",
        )(state_input)

        x = layers.Dense(
            body_dim,
            activation="tanh",
            name="classical_body",
        )(x)

        x = layers.Dense(
            32,
            activation="tanh",
            name="action_hidden",
        )(x)

        action_mean = layers.Dense(
            action_dim,
            activation="tanh",
            name="action_mean",
        )(x)

        self.actor = Model(state_input, action_mean, name="PPO_Actor")

        # ==================================================
        # EXPLORATION
        # ==================================================

        self.log_std = tf.Variable(
            initial_value=init_log_std * np.ones(action_dim),
            dtype=tf.float32,
            trainable=True,
            name="log_std",
        )

        # ==================================================
        # CRITIC (identical to the quantum agent's critic)
        # ==================================================

        critic_input = layers.Input(
            shape=(state_dim,), name="critic_state"
        )

        c = layers.Dense(128, activation="relu")(critic_input)
        c = layers.Dense(128, activation="relu")(c)
        value = layers.Dense(1, name="state_value")(c)

        self.critic = Model(critic_input, value, name="PPO_Critic")

        # ==================================================
        # OPTIMIZERS
        # ==================================================

        actor_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=learning_rate,
            decay_steps=lr_decay_steps,
            decay_rate=lr_decay_rate,
            staircase=False,
        )

        critic_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=learning_rate,
            decay_steps=lr_decay_steps,
            decay_rate=lr_decay_rate,
            staircase=False,
        )

        self.actor_optimizer = tf.keras.optimizers.Adam(actor_schedule)
        self.critic_optimizer = tf.keras.optimizers.Adam(critic_schedule)

    # ======================================================
    # Variables
    # ======================================================

    def actor_variables(self):
        return self.actor.trainable_variables + [self.log_std]

    # ======================================================
    # Acting
    # ======================================================

    def get_action(self, state):

        state = np.asarray(state, dtype=np.float32)

        if state.ndim == 1:
            state = state[None, :]

        state_tensor = tf.convert_to_tensor(state, dtype=tf.float32)

        mean = self.actor(state_tensor, training=False)

        std = tf.exp(self.log_std)
        noise = tf.random.normal(shape=tf.shape(mean))

        action = tf.clip_by_value(mean + noise * std, -1.0, 1.0)

        value = self.critic(state_tensor, training=False)

        log_probability = self._log_probability(action, mean, self.log_std)

        return (
            action.numpy()[0],
            float(value.numpy()[0, 0]),
            float(log_probability.numpy()[0]),
        )

    def predict_action(self, state):

        state = np.asarray(state, dtype=np.float32)

        if state.ndim == 1:
            state = state[None, :]

        mean = self.actor(
            tf.convert_to_tensor(state, dtype=tf.float32),
            training=False,
        )

        return mean.numpy()[0]

    def predict_value(self, state):

        state = np.asarray(state, dtype=np.float32)

        if state.ndim == 1:
            state = state[None, :]

        return float(
            self.critic(
                tf.convert_to_tensor(state, dtype=tf.float32),
                training=False,
            ).numpy()[0, 0]
        )

    # ======================================================
    # Gaussian log-probability
    # ======================================================

    def _log_probability(self, action, mean, log_std):

        std = tf.exp(log_std)

        log_prob = -0.5 * (
            ((action - mean) / std) ** 2
            + 2.0 * log_std
            + np.log(2.0 * np.pi)
        )

        return tf.reduce_sum(log_prob, axis=-1)

    # ======================================================
    # PPO update  (identical to the quantum agent)
    # ======================================================

    def train(
        self,
        states,
        actions,
        old_log_probs,
        returns,
        advantages,
        epochs=4,
        minibatch_size=64,
    ):

        states = tf.convert_to_tensor(states, dtype=tf.float32)
        actions = tf.convert_to_tensor(actions, dtype=tf.float32)
        old_log_probs = tf.convert_to_tensor(
            old_log_probs, dtype=tf.float32
        )
        returns = tf.convert_to_tensor(returns, dtype=tf.float32)
        advantages = tf.convert_to_tensor(advantages, dtype=tf.float32)

        advantages = (
            advantages - tf.reduce_mean(advantages)
        ) / (tf.math.reduce_std(advantages) + 1e-8)

        n = int(states.shape[0])
        actor_vars = self.actor_variables()

        for _ in range(epochs):

            indices = np.random.permutation(n)

            for start in range(0, n, minibatch_size):

                idx = indices[start:start + minibatch_size]

                mb_states = tf.gather(states, idx)
                mb_actions = tf.gather(actions, idx)
                mb_old_lp = tf.gather(old_log_probs, idx)
                mb_returns = tf.gather(returns, idx)
                mb_adv = tf.gather(advantages, idx)

                with tf.GradientTape() as tape:

                    mean = self.actor(mb_states, training=True)

                    new_lp = self._log_probability(
                        mb_actions, mean, self.log_std
                    )

                    ratio = tf.exp(new_lp - mb_old_lp)

                    clipped = tf.clip_by_value(
                        ratio,
                        1.0 - self.clip_ratio,
                        1.0 + self.clip_ratio,
                    )

                    policy_loss = -tf.reduce_mean(
                        tf.minimum(ratio * mb_adv, clipped * mb_adv)
                    )

                    entropy = tf.reduce_sum(
                        self.log_std + 0.5 * np.log(2.0 * np.pi * np.e)
                    )

                    actor_loss = (
                        policy_loss - self.entropy_coeff * entropy
                    )

                grads = tape.gradient(actor_loss, actor_vars)

                self._record_grad_norms(grads, actor_vars)

                grads, _ = tf.clip_by_global_norm(
                    [g if g is not None else tf.zeros_like(v)
                     for g, v in zip(grads, actor_vars)],
                    self.max_grad_norm,
                )

                self.actor_optimizer.apply_gradients(
                    zip(grads, actor_vars)
                )

                with tf.GradientTape() as ctape:

                    pred = tf.squeeze(
                        self.critic(mb_states, training=True), axis=-1
                    )

                    critic_loss = tf.reduce_mean(
                        tf.square(mb_returns - pred)
                    )

                cgrads = ctape.gradient(
                    critic_loss, self.critic.trainable_variables
                )

                cgrads, _ = tf.clip_by_global_norm(
                    cgrads, self.max_grad_norm
                )

                self.critic_optimizer.apply_gradients(
                    zip(cgrads, self.critic.trainable_variables)
                )

    # ======================================================
    # Diagnostics
    # ======================================================

    def _record_grad_norms(self, grads, variables):

        norms = {}

        for g, v in zip(grads, variables):
            norms[v.name] = 0.0 if g is None else float(tf.norm(g).numpy())

        self.last_grad_norms = norms

    # ======================================================
    # Persistence
    # ======================================================

    def save(self, models_dir, prefix="classical"):
        from pathlib import Path

        models_dir = Path(models_dir)
        models_dir.mkdir(parents=True, exist_ok=True)

        self.actor.save(models_dir / f"{prefix}_actor.keras")
        self.critic.save(models_dir / f"{prefix}_critic.keras")

        np.savez(
            models_dir / f"{prefix}_extra.npz",
            log_std=self.log_std.numpy(),
        )

    def load(self, models_dir, prefix="classical"):
        from pathlib import Path

        models_dir = Path(models_dir)

        self.actor = tf.keras.models.load_model(
            models_dir / f"{prefix}_actor.keras"
        )
        self.critic = tf.keras.models.load_model(
            models_dir / f"{prefix}_critic.keras"
        )

        data = np.load(models_dir / f"{prefix}_extra.npz")
        self.log_std.assign(data["log_std"])
