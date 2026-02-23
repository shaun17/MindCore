"""
engine_loop.py — Mind Engine Main Loop
Biomimetic Mind Engine

Chains five layers into a complete neural conduction circuit:
  Layer 0 (Noise) → Layer 1 (Sensors) → Layer 2 (Impulses) → Layer 3 (Personality) → Layer 4 (Output)

Each tick = 1 second executes a complete five-layer computation.
"""

import time
import json
import numpy as np
from datetime import datetime

from engine.config import (
    TICK_INTERVAL_SEC, SHORT_TERM_MEMORY_PATH,
    MOOD_DECAY_RATE,
)
from engine.layer0_noise import Layer0Core
from engine.layer1_sensors import Layer1Sensors
from engine.layer2_impulses import Layer2Impulses
from engine.layer3_personality import Layer3Personality
from engine.layer4_output import Layer4Output


class MindEngine:
    """
    Biomimetic Mind Engine — Five-layer neural pipeline controller.

    This class is the heart of the entire system.
    It's not a script, not a timer, but a continuously beating pulse.
    """

    def __init__(self, synapse_matrix: np.ndarray = None,
                 enable_circadian: bool = True,
                 save_outputs: bool = False):
        """
        Args:
            synapse_matrix: Layer 1→2 synapse matrix. None = random (for testing).
            enable_circadian: Whether to enable circadian rhythm modulation.
            save_outputs: Whether to save each output to file.
        """
        if synapse_matrix is None:
            import os
            from engine.config import DATA_DIR
            matrix_path = os.path.join(DATA_DIR, "Synapse_Matrix.npy")
            if os.path.exists(matrix_path):
                synapse_matrix = np.load(matrix_path)
                print(f"[MindEngine] 🧠 Successfully loaded auto-generated synapse matrix: {matrix_path}")
            else:
                print(f"[MindEngine] ⚠️ Synapse_Matrix.npy not found, using random synapse matrix")

        # Five-layer pipeline
        self.layer0 = Layer0Core(enable_circadian=enable_circadian)
        self.layer1 = Layer1Sensors()
        self.layer2 = Layer2Impulses(synapse_matrix=synapse_matrix)
        self.layer3 = Layer3Personality()
        self.layer4 = Layer4Output()

        self.save_outputs = save_outputs
        self.tick_count = 0
        self.total_fires = 0
        self.last_result = None

    def tick(self) -> dict:
        """
        Execute one complete five-layer computation.

        Returns:
            result: Complete status report with per-layer summary + final output
        """
        self.tick_count += 1

        # ── Layer 0: Noise Generation ──
        noise_vector = self.layer0.tick()
        layer0_stats = self.layer0.get_stats()

        # ── Layer 1: Sensor Reading ──
        sensor_vector = self.layer1.tick()
        mood_valence = self.layer1.get_mood_valence()
        active_sensors = self.layer1.get_active_sensors()

        # ── Layer 2: Impulse Emergence ──
        impulse_vector = self.layer2.tick(sensor_vector, noise_vector, mood_valence)
        fired_impulses = self.layer2.get_fired_impulses()
        membrane_state = self.layer2.get_membrane_state()

        # ── Layer 3: Personality Gate ──
        winners = self.layer3.tick(impulse_vector, mood_valence)

        # ── Layer 4: Output Translation ──
        output = self.layer4.tick(
            winners, mood_valence,
            active_sensors=active_sensors,
            membrane_state=membrane_state,
        )

        if self.save_outputs and output.get("should_speak"):
            self.layer4.save_output(output)

        if fired_impulses:
            self.total_fires += len(fired_impulses)

        # Build complete status report
        result = {
            "tick": self.tick_count,
            "timestamp": datetime.now().isoformat(),
            "layer0": {
                "circadian": layer0_stats.get("circadian_multiplier", 1.0),
                "hawkes_fires": layer0_stats.get("hawkes", {}).get("fired_count", 0),
            },
            "layer1": {
                "active_count": len(active_sensors),
                "active_sensors": active_sensors[:5],
                "mood_valence": round(mood_valence, 4),
            },
            "layer2": {
                "fired_count": len(fired_impulses),
                "fired": [f["name"] for f in fired_impulses],
                "membrane": membrane_state,
            },
            "layer3": {
                "winner_count": len(winners),
                "winners": [w["name"] for w in winners],
                "candidates": len(self.layer3.last_all_candidates),
            },
            "layer4": output,
        }

        self.last_result = result
        return result

    def run(self, num_ticks: int = None, realtime: bool = True,
            on_speak: callable = None, on_tick: callable = None):
        """
        Start the engine main loop.

        Args:
            num_ticks: Number of ticks. None = infinite.
            realtime: Whether to run at real-time intervals.
            on_speak: Callback when AI decides to speak: callback(output_dict)
            on_tick: Per-tick callback: callback(result_dict)
        """
        tick_num = 0
        try:
            while num_ticks is None or tick_num < num_ticks:
                tick_num += 1
                result = self.tick()

                if on_tick:
                    on_tick(result)

                if on_speak and result["layer4"].get("should_speak"):
                    on_speak(result["layer4"])

                if realtime:
                    time.sleep(TICK_INTERVAL_SEC)

        except KeyboardInterrupt:
            print("\n[MindEngine] Engine stopped。")

    def get_summary(self) -> dict:
        """Return engine runtime summary."""
        return {
            "total_ticks": self.tick_count,
            "total_impulse_fires": self.total_fires,
            "personality_profile": self.layer3.get_personality_profile(),
        }

    def reward(self, impulse_index: int, signal: float):
        """Send RL feedback signal to personality layer."""
        self.layer3.reward(impulse_index, signal)

    def reset(self):
        self.layer0.reset()
        self.layer2.reset()
        self.layer3.reset()
        self.layer4.reset()
        self.tick_count = 0
        self.total_fires = 0
        self.last_result = None
