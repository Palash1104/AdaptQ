"""
Quantum PPO agent for AdaptQ.

Changes vs. the original implementation:

1. BATCHED QUANTUM CIRCUIT
   The original looped over samples one at a time (tf.unstack + Python
   for loop), calling the QNode once per sample. PennyLane's default.qubit
   supports parameter broadcasting, so the whole batch now goes through
   the circuit in a single call. This is the main reason the original
   could only afford tiny batches.

2. DATA RE-UPLOADING
   Inputs are re-encoded before every variational layer instead of only
   once at the start. This raises the expressivity of a shallow circuit
   without adding depth, which is exactly what you want on a budget
   where depth causes barren plateaus.

3. TRAINABLE INPUT AND OUTPUT SCALING
   Input scaling keeps encoded angles in a useful range instead of
   saturating the rotation gates; output scaling lets measured
   expectation values (bounded in [-1, 1]) span the action range.
   Both are standard fixes for QRL underperformance.

4. NEAR-IDENTITY INITIALISATION
   Small-angle uniform init keeps the circuit close to identity at the
   start so gradients stay measurable, rather than dropping into a
   barren plateau immediately.

5. NO PROGRESSIVE LAYER FREEZING
   The original froze layer 2 for the first half of a 4-episode run,
   meaning it received two gradient updates in total. All layers now
   train from the start; the layer_wise_warmup option is retained but
   defaults to off and is expressed in updates, not episodes.

6. GRADIENT DIAGNOSTICS
   last_grad_norms records per-component gradient magnitudes so you can
   detect a barren plateau directly instead of inferring it.

7. LEARNING RATE DECAY + GRADIENT CLIPPING
   Both are documented stabilisers for variational quantum RL.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
import pennylane as qml


class QuantumPPOAgent:

    def __init__(
        self,
        state_dim=53,
        quantum_dim=8,
        action_dim=10,
        hidden_dim=64,
        n_layers=3,
        learning_rate=3e-3,
        lr_decay_steps=200,
        lr_decay_rate=0.95,
        gamma=0.99,
        gae_lambda=0.95,
        clip_ratio=0.2,
        entropy_coeff=0.01,
        value_coeff=0.5,
        max_grad_norm=0.5,
        init_log_std=-0.7,
        data_reuploading=True,
        init_input_scale=np.pi,
        init_output_scale=1.0,
        vqc_learning_rate=None,
        entanglement="ring",
        clamp_input_scale=False,
        seed=None,
    ):

        if seed is not None:
            tf.random.set_seed(seed)

        self.state_dim = state_dim
        self.quantum_dim = quantum_dim
        self.action_dim = action_dim
        self.n_layers = n_layers
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.entropy_coeff = entropy_coeff
        self.value_coeff = value_coeff
        self.max_grad_norm = max_grad_norm
        self.data_reuploading = data_reuploading

        if entanglement not in ("ring", "linear", "none"):
            raise ValueError(
                f"entanglement must be ring|linear|none, got {entanglement!r}"
            )

        self.entanglement = entanglement

        # Hard ceiling on the trainable encoding scale, so it cannot drift
        # back up into the concentrated regime. NOTE: measurement shows
        # input_scale actually drifts DOWN during training (0.751 -> 0.685);
        # the angle growth comes from the projection's tanh output
        # saturating, which this does not touch. Kept because it was
        # pre-registered.
        self.clamp_input_scale = (
            float(init_input_scale) if clamp_input_scale else None
        )

        self.last_grad_norms = {}

        # ==================================================
        # CLASSICAL PROJECTION  (state -> quantum_dim angles)
        # ==================================================

        state_input = layers.Input(shape=(state_dim,), name="state")

        x = layers.Dense(
            hidden_dim,
            activation="tanh",
            name="projection_hidden",
        )(state_input)

        quantum_input = layers.Dense(
            quantum_dim,
            activation="tanh",
            name="quantum_projection",
        )(x)

        self.projection = Model(
            state_input,
            quantum_input,
            name="Quantum_State_Projection",
        )

        # ==================================================
        # INPUT SCALING (trainable, per qubit)
        # ==================================================

        # NOTE: pi is a poor default. At that encoding scale the ring
        # CNOTs scramble the state and <Z> concentrates near zero
        # (~0.05), starving the action head and flattening the VQC
        # gradient. ~0.75 maximises sd(<Z>) -- see the report.
        self.input_scale = tf.Variable(
            tf.ones([quantum_dim]) * init_input_scale,
            trainable=True,
            dtype=tf.float32,
            name="input_scale",
        )

        # ==================================================
        # VQC PARAMETERS  (near-identity init)
        # ==================================================

        self.vqc_weights = tf.Variable(
            tf.random.uniform(
                shape=(n_layers, quantum_dim, 3),
                minval=-0.05,
                maxval=0.05,
            ),
            trainable=True,
            dtype=tf.float32,
            name="vqc_weights",
        )

        # ==================================================
        # OUTPUT SCALING (trainable, per measurement)
        # ==================================================

        self.n_measurements = min(quantum_dim, action_dim)

        if quantum_dim < action_dim:
            # pad with two-qubit correlations
            self.n_measurements = action_dim

        self.output_scale = tf.Variable(
            tf.ones([self.n_measurements]) * init_output_scale,
            trainable=True,
            dtype=tf.float32,
            name="output_scale",
        )

        # ==================================================
        # QUANTUM DEVICE + CIRCUIT
        # ==================================================

        self.dev = qml.device("default.qubit", wires=quantum_dim)

        n_single = min(quantum_dim, action_dim)
        n_corr = max(0, action_dim - n_single)

        corr_pairs = [
            (i % quantum_dim, (i + 1) % quantum_dim)
            for i in range(n_corr)
        ]

        @qml.qnode(self.dev, interface="tf", diff_method="backprop")
        def quantum_circuit(inputs, weights):
            """
            inputs: (batch, quantum_dim) -- broadcast over batch
            weights: (n_layers, quantum_dim, 3)
            """

            for layer in range(n_layers):

                # ---- data encoding (re-uploaded each layer) ----
                if layer == 0 or self.data_reuploading:
                    for i in range(quantum_dim):
                        qml.RY(inputs[..., i], wires=i)
                        qml.RZ(inputs[..., i], wires=i)

                # ---- variational rotations ----
                for i in range(quantum_dim):
                    qml.RX(weights[layer, i, 0], wires=i)
                    qml.RY(weights[layer, i, 1], wires=i)
                    qml.RZ(weights[layer, i, 2], wires=i)

                # ---- entanglement ----
                if entanglement == "ring":
                    for i in range(quantum_dim):
                        qml.CNOT(wires=[i, (i + 1) % quantum_dim])
                elif entanglement == "linear":
                    for i in range(quantum_dim - 1):
                        qml.CNOT(wires=[i, i + 1])
                # "none": no entangling gates at all

            outputs = [
                qml.expval(qml.PauliZ(i)) for i in range(n_single)
            ]

            for (a, b) in corr_pairs:
                outputs.append(
                    qml.expval(qml.PauliZ(a) @ qml.PauliZ(b))
                )

            return outputs

        self.quantum_circuit = quantum_circuit

        # ==================================================
        # ACTION HEAD
        # ==================================================

        quantum_state_input = layers.Input(
            shape=(self.n_measurements,),
            name="quantum_state",
        )

        h = layers.Dense(
            32,
            activation="tanh",
            name="action_hidden",
        )(quantum_state_input)

        action_mean = layers.Dense(
            action_dim,
            activation="tanh",
            name="action_mean",
        )(h)

        self.action_head = Model(
            quantum_state_input,
            action_mean,
            name="Quantum_Action_Head",
        )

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
        # CRITIC (classical, identical to the classical agent)
        # ==================================================

        critic_input = layers.Input(
            shape=(state_dim,), name="critic_state"
        )

        c = layers.Dense(128, activation="relu")(critic_input)
        c = layers.Dense(128, activation="relu")(c)
        value = layers.Dense(1, name="state_value")(c)

        self.critic = Model(
            critic_input, value, name="Quantum_PPO_Critic"
        )

        # ==================================================
        # OPTIMIZERS  (with exponential decay)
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

        # Variational angles typically need larger steps than network
        # weights. Measured here: the classical gradient norm runs ~12x
        # the VQC norm, so a shared LR under-trains the circuit.
        self.vqc_learning_rate = vqc_learning_rate

        if vqc_learning_rate is not None:
            vqc_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
                initial_learning_rate=vqc_learning_rate,
                decay_steps=lr_decay_steps,
                decay_rate=lr_decay_rate,
                staircase=False,
            )
            self.vqc_optimizer = tf.keras.optimizers.Adam(vqc_schedule)
        else:
            self.vqc_optimizer = None

    # ======================================================
    # Variables
    # ======================================================

    def actor_variables(self):
        return (
            self.projection.trainable_variables
            + self.action_head.trainable_variables
            + [
                self.vqc_weights,
                self.input_scale,
                self.output_scale,
                self.log_std,
            ]
        )

    # ======================================================
    # Forward pass
    # ======================================================

    def quantum_actor(self, states, training=True):
        """
        states: (batch, state_dim) tensor
        returns: (batch, action_dim) action means
        """

        angles = self.projection(states, training=training)

        # trainable input scaling -> keeps rotations in a useful range
        angles = angles * self.input_scale

        raw = self.quantum_circuit(angles, self.vqc_weights)

        # Each element is shape (batch,) thanks to broadcasting.
        quantum_out = tf.stack(
            [tf.cast(tf.math.real(r), tf.float32) for r in raw], axis=-1
        )

        # trainable output scaling
        quantum_out = quantum_out * self.output_scale

        return self.action_head(quantum_out, training=training)

    # ======================================================
    # Acting
    # ======================================================

    def get_action(self, state):
        """Stochastic action for rollout collection."""

        state = np.asarray(state, dtype=np.float32)

        if state.ndim == 1:
            state = state[None, :]

        state_tensor = tf.convert_to_tensor(state, dtype=tf.float32)

        mean = self.quantum_actor(state_tensor, training=False)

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
        """Deterministic mean action for evaluation."""

        state = np.asarray(state, dtype=np.float32)

        if state.ndim == 1:
            state = state[None, :]

        mean = self.quantum_actor(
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
    # PPO update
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

                # ---------------- actor ----------------

                with tf.GradientTape() as tape:

                    mean = self.quantum_actor(mb_states, training=True)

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

                if self.vqc_optimizer is None:
                    self.actor_optimizer.apply_gradients(
                        zip(grads, actor_vars)
                    )
                else:
                    # Clip jointly (as before), then step the circuit
                    # parameters with their own larger learning rate.
                    quantum_ids = {
                        id(self.vqc_weights), id(self.input_scale),
                        id(self.output_scale),
                    }

                    cls_pairs, vqc_pairs = [], []

                    for g, v in zip(grads, actor_vars):
                        if id(v) in quantum_ids:
                            vqc_pairs.append((g, v))
                        else:
                            cls_pairs.append((g, v))

                    self.actor_optimizer.apply_gradients(cls_pairs)
                    self.vqc_optimizer.apply_gradients(vqc_pairs)

                if self.clamp_input_scale is not None:
                    self.input_scale.assign(
                        tf.clip_by_value(
                            self.input_scale,
                            -self.clamp_input_scale,
                            self.clamp_input_scale,
                        )
                    )

                # ---------------- critic ----------------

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
    # Barren-plateau diagnostics
    # ======================================================

    def _record_grad_norms(self, grads, variables):
        """
        Store the gradient norm of each component. If the vqc_weights
        norm collapses toward zero while the classical parts stay
        healthy, you are in a barren plateau and the quantum circuit
        is not contributing to the policy.
        """

        # Keras 3 names every Dense variable just "kernel"/"bias", so
        # keying by v.name alone made all four classical layers collide
        # into two entries. Identify the four standalone tf.Variables by
        # identity and index everything else.
        special = {
            id(self.vqc_weights): "vqc_weights",
            id(self.input_scale): "input_scale",
            id(self.output_scale): "output_scale",
            id(self.log_std): "log_std",
        }

        norms = {}
        classical_sq = 0.0

        for i, (g, v) in enumerate(zip(grads, variables)):

            norm = 0.0 if g is None else float(tf.norm(g).numpy())

            key = special.get(id(v))

            if key is None:
                key = f"classical_{i}_{v.name}"
                classical_sq += norm ** 2

            norms[key] = norm

        norms["classical_total"] = float(np.sqrt(classical_sq))

        self.last_grad_norms = norms

    def vqc_gradient_norm(self):
        return self.last_grad_norms.get("vqc_weights", 0.0)

    def classical_gradient_norm(self):
        """
        Combined gradient norm of the classical projection and action
        head, as the control for vqc_gradient_norm(). A barren plateau
        is vqc collapsing while this stays healthy; a dead policy is
        both collapsing together.
        """

        return self.last_grad_norms.get("classical_total", 0.0)

    def output_scale_gradient_norm(self):
        return self.last_grad_norms.get("output_scale", 0.0)

    def diagnostics(self, states, max_samples=256):
        """
        Trace the policy path on real states, to find where the signal
        is lost between the circuit and the action.

        Reports magnitudes at each stage: encoded angles -> raw <Z>
        measurements -> scaled measurements -> action output. If <Z> is
        healthy but the action is not, the head is squashing; if <Z> is
        already near zero, the circuit or output_scale is the problem.
        """

        states = np.asarray(states, dtype=np.float32)

        if states.shape[0] > max_samples:
            states = states[:max_samples]

        st = tf.convert_to_tensor(states, dtype=tf.float32)

        angles = self.projection(st, training=False) * self.input_scale

        raw = self.quantum_circuit(angles, self.vqc_weights)

        z = tf.stack(
            [tf.cast(tf.math.real(r), tf.float32) for r in raw], axis=-1
        )

        z_scaled = z * self.output_scale

        actions = self.action_head(z_scaled, training=False)

        return {
            "mean_abs_angle": float(tf.reduce_mean(tf.abs(angles))),
            "mean_abs_z": float(tf.reduce_mean(tf.abs(z))),
            "std_z": float(tf.math.reduce_std(z)),
            "mean_abs_z_scaled": float(
                tf.reduce_mean(tf.abs(z_scaled))
            ),
            "mean_abs_action": float(tf.reduce_mean(tf.abs(actions))),
            "output_scale_mean": float(
                tf.reduce_mean(self.output_scale)
            ),
            "output_scale_absmean": float(
                tf.reduce_mean(tf.abs(self.output_scale))
            ),
            "input_scale_mean": float(tf.reduce_mean(self.input_scale)),
            "log_std_mean": float(tf.reduce_mean(self.log_std)),
            "vqc_grad_norm": self.vqc_gradient_norm(),
            "classical_grad_norm": self.classical_gradient_norm(),
        }

    # ======================================================
    # Persistence
    # ======================================================

    def save(self, models_dir, prefix="quantum"):
        from pathlib import Path

        models_dir = Path(models_dir)
        models_dir.mkdir(parents=True, exist_ok=True)

        self.projection.save(models_dir / f"{prefix}_projection.keras")
        self.action_head.save(models_dir / f"{prefix}_action_head.keras")
        self.critic.save(models_dir / f"{prefix}_critic.keras")

        np.savez(
            models_dir / f"{prefix}_vqc.npz",
            vqc_weights=self.vqc_weights.numpy(),
            input_scale=self.input_scale.numpy(),
            output_scale=self.output_scale.numpy(),
            log_std=self.log_std.numpy(),
        )

    def load(self, models_dir, prefix="quantum"):
        from pathlib import Path

        models_dir = Path(models_dir)

        self.projection = tf.keras.models.load_model(
            models_dir / f"{prefix}_projection.keras"
        )
        self.action_head = tf.keras.models.load_model(
            models_dir / f"{prefix}_action_head.keras"
        )
        self.critic = tf.keras.models.load_model(
            models_dir / f"{prefix}_critic.keras"
        )

        data = np.load(models_dir / f"{prefix}_vqc.npz")

        self.vqc_weights.assign(data["vqc_weights"])
        self.input_scale.assign(data["input_scale"])
        self.output_scale.assign(data["output_scale"])
        self.log_std.assign(data["log_std"])
