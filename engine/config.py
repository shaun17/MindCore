"""
config.py — Global Hyperparameters
Biomimetic Mind Engine

All tunable parameters are centralized here. No magic numbers in other files.
"""

import numpy as np
import math

# ============================================================
# System-Level Parameters
# ============================================================
TICK_INTERVAL_SEC = 1.0          # Main loop tick interval (seconds)

# ============================================================
# Layer 0: Noise Generator Node Counts
# ============================================================
PINK_NOISE_NODES   = 1000       # Pink noise node count
OU_PROCESS_NODES   = 1000       # Ornstein-Uhlenbeck node count
HAWKES_NODES       = 500        # Hawkes process node count
MARKOV_NODES       = 500        # Markov chain node count
TOTAL_LAYER0_NODES = PINK_NOISE_NODES + OU_PROCESS_NODES + HAWKES_NODES + MARKOV_NODES  # 3000

# ============================================================
# Engine 1: Pink Noise Parameters (1/f Noise)
# ============================================================
PINK_NOISE_NUM_OCTAVES = 16     # Voss-McCartney algorithm octave layers
                                 # More → stronger long-range correlation, smoother mood baseline

# ============================================================
# Engine 2: Ornstein-Uhlenbeck Process Parameters
# ============================================================
OU_THETA = 0.15                 # Mean-reversion rate (rubber band force)
                                 # Higher → faster return to baseline after deviation
OU_MU    = 0.0                  # Physiological baseline (normal state mean)
OU_SIGMA = 0.3                  # Random perturbation intensity
                                 # Higher → more volatile fluctuations
OU_DT    = 1.0                  # Discretization time step (corresponds to 1 tick)

# ============================================================
# Engine 3: Hawkes Process Parameters
# ============================================================
HAWKES_MU0   = 0.02             # Base firing probability (very low, quiet most of the time)
HAWKES_ALPHA = 0.5              # Post-trigger excitation intensity spike
HAWKES_BETA  = 1.0              # Excitation intensity exponential decay rate
                                 # alpha/beta < 1 ensures the process doesn't explode
HAWKES_HISTORY_WINDOW = 50      # Only keep last N trigger events (memory optimization)

# ============================================================
# Engine 4: Markov Chain Parameters
# ============================================================
MARKOV_STATES = ["idle", "focused", "reminiscing"]  # Discrete subconscious states
MARKOV_NUM_STATES = len(MARKOV_STATES)

# State transition probability matrix P[i][j] = P(X_{n+1}=j | X_n=i)
#                    idle   focused  reminiscing
MARKOV_TRANSITION = np.array([
    [0.70,  0.20,    0.10],     # idle →
    [0.15,  0.70,    0.15],     # focused →
    [0.20,  0.10,    0.70],     # reminiscing →
], dtype=np.float64)

# Float output values for each state: used to convert to continuous tensor
MARKOV_STATE_VALUES = np.array([0.0, 0.6, 1.0], dtype=np.float64)
# idle=0.0 (blank, no output), focused=0.6 (moderate), reminiscing=1.0 (high-energy recall)

# ============================================================
# Circadian Rhythm Parameters (Circadian Modulation)
# ============================================================
CIRCADIAN_PEAK_HOUR   = 21.0    # Peak activity hour (9 PM)
CIRCADIAN_TROUGH_HOUR = 4.0     # Minimum activity hour (4 AM)
CIRCADIAN_MIN_MULT    = 0.05    # Minimum multiplier at trough (near-sleep)
CIRCADIAN_MAX_MULT    = 1.5     # Maximum multiplier at peak

# ============================================================
# Layer 1: Sensor Node Counts
# ============================================================
LAYER1_BODY_NODES    = 50       # Body/physiological switches
LAYER1_ENV_NODES     = 50       # Environment switches
LAYER1_SOCIAL_NODES  = 50       # Social/context switches
TOTAL_LAYER1_NODES   = LAYER1_BODY_NODES + LAYER1_ENV_NODES + LAYER1_SOCIAL_NODES  # 150

# ============================================================
# Layer 2: Impulse Node Count & Burst Tuning
# ============================================================
TOTAL_LAYER2_NODES = 150        # Total subconscious impulse count

# Base firing threshold offset (controls overall speaking frequency)
# - 12.5: Default realistic mode (~2-3 bursts/hour)
# - 11.0: Active mode (~1 burst/10 minutes)
# - 10.0: Burst test mode (~1 burst/2 minutes)
BURST_BASE_OFFSET = 12.5

# ============================================================
# Layer 3: Personality Gate
# ============================================================
TOTAL_LAYER3_NODES = 150        # 1:1 mapping with Layer 2
PERSONALITY_INIT_WEIGHT = 0.5   # Initial personality weight (blank slate)

# ============================================================
# Layer 4: Output Template
# ============================================================
TOTAL_LAYER4_NODES = 10         # Output prompt template count

# ============================================================
# Psychological Dynamics Parameters
# ============================================================
MOOD_DECAY_RATE = 0.9998        # Per-tick mood_valence decay coefficient (~58 min half-life)
COMFORT_BASE_DELTA = 0.2        # Base healing power of comforting interactions
HABITUATION_HALFLIFE_HOURS = 24 # Habituation half-life (hours)

# ============================================================
# Data File Paths
# ============================================================
import os
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(_PROJECT_ROOT, "data")
SENSOR_STATE_PATH = os.path.join(DATA_DIR, "Sensor_State.json")
SHORT_TERM_MEMORY_PATH = os.path.join(DATA_DIR, "ShortTermMemory.json")
LONG_TERM_MEMORY_PATH = os.path.join(DATA_DIR, "LongTermMemory.json")
OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "output")
