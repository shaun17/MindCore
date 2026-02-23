"""
layer0_noise.py — Layer 0: Stochastic Core
Biomimetic Mind Engine

Four-engine composite drive:
  1. PinkNoiseEngine      — 1/f noise, emotional inertia and baseline
  2. OUProcessEngine      — Ornstein-Uhlenbeck, physiological homeostasis
  3. HawkesEngine         — Self-exciting point process, thought avalanche
  4. MarkovChainEngine    — Discrete state jumps, attention drift

Each tick outputs concatenated Noise_Vector shape=(3000,), managed by Layer0Core.
"""

import numpy as np
import math
from datetime import datetime
from engine.config import (
    PINK_NOISE_NODES, PINK_NOISE_NUM_OCTAVES,
    OU_PROCESS_NODES, OU_THETA, OU_MU, OU_SIGMA, OU_DT,
    HAWKES_NODES, HAWKES_MU0, HAWKES_ALPHA, HAWKES_BETA, HAWKES_HISTORY_WINDOW,
    MARKOV_NODES, MARKOV_NUM_STATES, MARKOV_TRANSITION, MARKOV_STATE_VALUES,
    CIRCADIAN_PEAK_HOUR, CIRCADIAN_TROUGH_HOUR,
    CIRCADIAN_MIN_MULT, CIRCADIAN_MAX_MULT,
    TOTAL_LAYER0_NODES,
)


# ================================================================
# Engine 1: Pink Noise (1/f Noise)
# ================================================================
class PinkNoiseEngine:
    """
    Voss-McCartney algorithm for generating 1/f pink noise.

    Principle: Maintains num_octaves independent white noise sources, each
    updating at different frequencies (every 2^k ticks), summed to produce
    a long-range correlated sequence with power spectral density S(f) ~ 1/f.

    Output normalized to [-1, 1].
    """

    def __init__(self, num_nodes: int = PINK_NOISE_NODES,
                 num_octaves: int = PINK_NOISE_NUM_OCTAVES):
        self.num_nodes = num_nodes
        self.num_octaves = num_octaves
        self.tick_count = 0

        # Each octave holds a shape=(num_nodes,) random value array
        self.octave_values = np.random.randn(num_octaves, num_nodes).astype(np.float64)

        # Normalization factor: max theoretical superposition amplitude
        self._norm = num_octaves * 3.0  # empirical normalization

    def tick(self) -> np.ndarray:
        """Generate one tick of pink noise tensor. shape=(num_nodes,)"""
        self.tick_count += 1

        # Voss-McCartney: octave k updates every 2^k ticks
        for k in range(self.num_octaves):
            period = 1 << k  # 2^k
            if self.tick_count % period == 0:
                self.octave_values[k] = np.random.randn(self.num_nodes)

        # Sum all octave layers
        raw = np.sum(self.octave_values, axis=0)

        # Normalize to [-1, 1]
        output = np.clip(raw / self._norm, -1.0, 1.0)
        return output

    def reset(self):
        self.tick_count = 0
        self.octave_values = np.random.randn(self.num_octaves, self.num_nodes)


# ================================================================
# Engine 2: Ornstein-Uhlenbeck Process
# ================================================================
class OUProcessEngine:
    """
    Discretized Euler-Maruyama method for solving the OU SDE:
        dx_t = θ(μ - x_t)dt + σ dW_t

    Property: Mean-reverting, perturbed by randomness but always pulled back to baseline.
    Simulates fatigue, dopamine baseline, and other physiological fluctuations.

    Output roughly in [-1, 1] (soft limit via tanh compression).
    """

    def __init__(self, num_nodes: int = OU_PROCESS_NODES,
                 theta: float = OU_THETA, mu: float = OU_MU,
                 sigma: float = OU_SIGMA, dt: float = OU_DT):
        self.num_nodes = num_nodes
        self.theta = theta
        self.mu = mu
        self.sigma = sigma
        self.dt = dt

        # Initial state: slight perturbation around baseline
        self.state = np.random.randn(num_nodes).astype(np.float64) * 0.1 + mu

    def tick(self) -> np.ndarray:
        """Execute one Euler-Maruyama step. shape=(num_nodes,)"""
        dW = np.random.randn(self.num_nodes) * math.sqrt(self.dt)
        drift = self.theta * (self.mu - self.state) * self.dt
        diffusion = self.sigma * dW

        self.state = self.state + drift + diffusion

        # Prevent state overflow (inf/nan) from large dt
        self.state = np.clip(self.state, -100.0, 100.0)

        # Soft-compress to [-1, 1] via tanh
        return np.tanh(self.state)

    def reset(self):
        self.state = np.random.randn(self.num_nodes) * 0.1 + self.mu


# ================================================================
# Engine 3: Hawkes Process
# ================================================================
class HawkesEngine:
    """
    Self-exciting point process, modeling neuronal firing avalanche effect.

    Conditional intensity:
        λ(t) = μ₀ + Σ α·exp(-β·(t - tᵢ))

    Quiet most ticks (output 0), but once triggered causes brief chain reactions.

    Output: 0 (not fired) or positive float (firing intensity).
    """

    def __init__(self, num_nodes: int = HAWKES_NODES,
                 mu0: float = HAWKES_MU0, alpha: float = HAWKES_ALPHA,
                 beta: float = HAWKES_BETA,
                 history_window: int = HAWKES_HISTORY_WINDOW):
        self.num_nodes = num_nodes
        self.mu0 = mu0
        self.alpha = alpha
        self.beta = beta
        self.history_window = history_window
        self.current_tick = 0

        # Each node independently maintains firing history (tick numbers)
        # 2D list: history[node_idx] = [tick1, tick2, ...]
        self.history = [[] for _ in range(num_nodes)]

    def _compute_intensity(self, node_idx: int) -> float:
        """Compute conditional intensity lambda(t) for a single node at current tick."""
        intensity = self.mu0
        for past_tick in self.history[node_idx]:
            dt = self.current_tick - past_tick
            if dt > 0:
                intensity += self.alpha * math.exp(-self.beta * dt)
        return intensity

    def tick(self) -> np.ndarray:
        """
        For each node:
        1. Compute current conditional intensity lambda(t)
        2. Bernoulli sample with probability lambda(t)
        3. If fired: record history and output intensity; otherwise output 0
        """
        self.current_tick += 1
        output = np.zeros(self.num_nodes, dtype=np.float64)

        # Batch compute conditional intensity for all nodes
        intensities = np.full(self.num_nodes, self.mu0, dtype=np.float64)
        for i in range(self.num_nodes):
            for past_tick in self.history[i]:
                dt = self.current_tick - past_tick
                if dt > 0:
                    try:
                        # Clamp exponent to avoid overflow
                        exp_val = math.exp(max(-700.0, -self.beta * dt))
                        intensities[i] += self.alpha * exp_val
                    except OverflowError:
                        pass

        # Clip probability to [0, 1]
        probs = np.clip(intensities, 0.0, 1.0)

        # Bernoulli sampling: decide which nodes fire this tick
        fires = np.random.random(self.num_nodes) < probs

        for i in range(self.num_nodes):
            if fires[i]:
                # Record firing time
                self.history[i].append(self.current_tick)
                # Trim history window
                if len(self.history[i]) > self.history_window:
                    self.history[i] = self.history[i][-self.history_window:]
                # Output current intensity
                output[i] = intensities[i]

        return output

    def reset(self):
        self.current_tick = 0
        self.history = [[] for _ in range(self.num_nodes)]


# ================================================================
# Engine 4: Markov Chain
# ================================================================
class MarkovChainEngine:
    """
    Discrete state transition chain, modeling attention drift and mind-wandering.

    Each node independently maintains a discrete state (idle/focused/reminiscing),
    randomly transitioning each tick according to the transition probability matrix.
    Output is the float-encoded value of each state.
    """

    def __init__(self, num_nodes: int = MARKOV_NODES,
                 transition_matrix: np.ndarray = MARKOV_TRANSITION,
                 state_values: np.ndarray = MARKOV_STATE_VALUES):
        self.num_nodes = num_nodes
        self.transition = transition_matrix  # shape=(num_states, num_states)
        self.state_values = state_values     # shape=(num_states,)
        self.num_states = len(state_values)

        # Randomly initialize each node's state
        self.states = np.random.randint(0, self.num_states, size=num_nodes)

    def tick(self) -> np.ndarray:
        """
        Each node samples its next state from its current state's transition row.
        Output shape=(num_nodes,), values are float-encoded states.
        """
        new_states = np.empty(self.num_nodes, dtype=np.int64)

        # Batch sample by current state group (much faster than per-node loop)
        for s in range(self.num_states):
            mask = (self.states == s)
            count = np.sum(mask)
            if count > 0:
                # Sample from transition probability row
                new_states[mask] = np.random.choice(
                    self.num_states, size=count, p=self.transition[s]
                )

        self.states = new_states

        # Map discrete states to float values
        return self.state_values[self.states]

    def reset(self):
        self.states = np.random.randint(0, self.num_states, size=self.num_nodes)


# ================================================================
# Circadian Multiplier
# ================================================================
def compute_circadian_multiplier(current_hour: float = None) -> float:
    """
    Map current time to circadian activity multiplier.

    Uses a shifted cosine function:
        Maximum at peak_hour, minimum at trough_hour.

    Args:
        current_hour: Current hour (0-24 float). None to auto-read system clock.

    Returns:
        Multiplier value in range [CIRCADIAN_MIN_MULT, CIRCADIAN_MAX_MULT]
    """
    if current_hour is None:
        now = datetime.now()
        current_hour = now.hour + now.minute / 60.0

    # Cosine peak at peak_hour, period 24 hours
    phase = 2.0 * math.pi * (current_hour - CIRCADIAN_PEAK_HOUR) / 24.0
    cosine = math.cos(phase)  # range [-1, 1]

    # Linear map to [min, max]
    mid = (CIRCADIAN_MAX_MULT + CIRCADIAN_MIN_MULT) / 2.0
    amp = (CIRCADIAN_MAX_MULT - CIRCADIAN_MIN_MULT) / 2.0
    multiplier = mid + amp * cosine

    return multiplier


# ================================================================
# Layer 0 Composite Core
# ================================================================
class Layer0Core:
    """
    Layer 0 controller: manages four engines, runs in parallel each tick and concatenates output.

    Output: Noise_Vector shape=(3000,)
          = [Pink(1000) | OU(1000) | Hawkes(500) | Markov(500)]

    Optional: multiply by Circadian_Multiplier for day/night modulation.
    """

    def __init__(self, enable_circadian: bool = True):
        self.pink = PinkNoiseEngine()
        self.ou = OUProcessEngine()
        self.hawkes = HawkesEngine()
        self.markov = MarkovChainEngine()
        self.enable_circadian = enable_circadian

        self.tick_count = 0
        self.last_output = None
        self.last_circadian = 1.0

    def tick(self, current_hour: float = None) -> np.ndarray:
        """
        Execute one complete Layer 0 computation.

        Returns:
            Noise_Vector: shape=(TOTAL_LAYER0_NODES,) = (3000,)
        """
        self.tick_count += 1

        # Four engines produce output in parallel
        pink_out = self.pink.tick()       # (1000,)
        ou_out = self.ou.tick()           # (1000,)
        hawkes_out = self.hawkes.tick()   # (500,)
        markov_out = self.markov.tick()   # (500,)

        # Concatenate
        noise_vector = np.concatenate([pink_out, ou_out, hawkes_out, markov_out])

        # Circadian modulation
        if self.enable_circadian:
            self.last_circadian = compute_circadian_multiplier(current_hour)
            noise_vector = noise_vector * self.last_circadian

        self.last_output = noise_vector
        return noise_vector

    def get_stats(self) -> dict:
        """Return statistical summary for current tick (for debugging/logging)."""
        if self.last_output is None:
            return {"tick": 0, "status": "not_started"}

        total = TOTAL_LAYER0_NODES
        pink_slice = self.last_output[:PINK_NOISE_NODES]
        ou_slice = self.last_output[PINK_NOISE_NODES:PINK_NOISE_NODES + OU_PROCESS_NODES]
        hawkes_slice = self.last_output[PINK_NOISE_NODES + OU_PROCESS_NODES:
                                         PINK_NOISE_NODES + OU_PROCESS_NODES + HAWKES_NODES]
        markov_slice = self.last_output[-MARKOV_NODES:]

        return {
            "tick": self.tick_count,
            "circadian_multiplier": round(self.last_circadian, 4),
            "noise_vector_shape": self.last_output.shape,
            "pink": {
                "mean": round(float(np.mean(pink_slice)), 4),
                "std": round(float(np.std(pink_slice)), 4),
                "min": round(float(np.min(pink_slice)), 4),
                "max": round(float(np.max(pink_slice)), 4),
            },
            "ou": {
                "mean": round(float(np.mean(ou_slice)), 4),
                "std": round(float(np.std(ou_slice)), 4),
                "min": round(float(np.min(ou_slice)), 4),
                "max": round(float(np.max(ou_slice)), 4),
            },
            "hawkes": {
                "fired_count": int(np.sum(hawkes_slice > 0)),
                "total_nodes": HAWKES_NODES,
                "max_intensity": round(float(np.max(hawkes_slice)), 4),
            },
            "markov": {
                "mean": round(float(np.mean(markov_slice)), 4),
                "unique_values": sorted(set(np.round(markov_slice, 2).tolist())),
            },
        }

    def reset(self):
        self.pink.reset()
        self.ou.reset()
        self.hawkes.reset()
        self.markov.reset()
        self.tick_count = 0
        self.last_output = None
        self.last_circadian = 1.0
