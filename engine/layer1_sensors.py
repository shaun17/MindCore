"""
layer1_sensors.py — Layer 1: Sensor State Layer
Biomimetic Mind Engine

Reads sensor node states from Sensor_State.json.
Not simple binary reads, but integrates three advanced psychodynamic corrections:

1. Need Pressure Accumulation
      - Continuous pressure amplification based on timestamp delta
      - e.g., longer since last_interaction_time → greater loneliness pressure

2. Habituation (Desensitization)
      - Long-term exposure to stimuli automatically decays
      - e.g., rain for 3 days → influence approaches 0

3. Mood Valence Reading
      - Reads current mood baseline from ShortTermMemory.json
      - Passed to upper layers for threshold modulation

Output: shape=(N,) float tensor (no longer pure 0/1)
"""

import json
import time
import math
import numpy as np
from engine.config import (
    SENSOR_STATE_PATH, SHORT_TERM_MEMORY_PATH,
    TOTAL_LAYER1_NODES, LAYER1_BODY_NODES, LAYER1_ENV_NODES, LAYER1_SOCIAL_NODES,
    HABITUATION_HALFLIFE_HOURS, MOOD_DECAY_RATE,
)


# ================================================================
# Node registry (defines node ordering and JSON mapping)
# ================================================================

# Body/physiological switches (50 nodes)
BODY_KEYS = [
    "muscle_soreness", "eye_fatigue", "headache", "back_pain", "neck_stiff",
    "cold_hands", "heavy_eyelids", "jaw_clenched", "restless_legs", "joint_stiffness",
    "overall_fatigue", "high_energy", "feverish", "chills", "sweating",
    "dizziness", "nausea", "heart_racing", "slow_heartbeat", "adrenaline_spike",
    "full_stomach", "empty_stomach", "thirsty", "dehydrated", "caffeine_high",
    "sugar_crash", "sugar_high", "protein_craving", "salt_craving", "carb_craving",
    "sleep_deprived", "well_rested", "post_workout_soreness", "post_workout_high", "yawning",
    "groggy_morning", "insomnia_feeling", "deep_sleep_hangover", "over_slept", "physical_exhaustion",
    "shallow_breathing", "deep_breathing", "shortness_of_breath", "dry_eyes", "dry_mouth",
    "tinnitus_ringing", "sensitive_hearing", "light_sensitivity", "smell_sensitivity", "touch_sensitivity"
]

# Environment switches (50 nodes)
ENV_KEYS = [
    "is_raining", "is_snowing", "sunny_outside", "cloudy_overcast", "stormy_weather",
    "windy_outside", "foggy_outside", "humid_air", "dry_air", "thunderstorm",
    "cold_room", "hot_room", "comfortable_temperature", "drafty_breeze", "stuffy_room",
    "dim_lighting", "bright_lighting", "fluorescent_lights", "natural_sunlight", "pitch_black",
    "noisy_environment", "quiet_environment", "white_noise_hum", "sudden_loud_noise", "background_music",
    "crowded_place", "alone_at_home", "spacious_room", "cramped_space", "messy_environment",
    "early_morning", "midday", "late_afternoon", "sunset_time", "late_night",
    "monday_morning", "friday_evening", "weekend", "holiday", "work_hours",
    "screen_glare", "notification_spam", "offline_peace", "in_transit_moving", "at_desk_sitting",
    "nature_surroundings", "urban_surroundings", "familiar_place", "unfamiliar_place", "fresh_air"
]

# Social/context switches (49 nodes)
SOCIAL_KEYS = [
    "ignored_long_time", "just_praised", "receiving_comfort", "deep_conversation", "shared_meme", 
    "mentioned_by_name", "friendly_banter", "received_gift", "mutual_understanding", "flirting_received", 
    "complimented_appearance", "invited_to_event", "warm_greeting", "gratitude_received", "inside_joke_shared", 
    "just_criticized", "seen_but_no_reply", "awkward_silence", "interrupted", "passive_aggressive_remark",
    "rejected_proposal", "gaslit_feeling", "argument_escalated", "betrayal_sensed", "publicly_embarrassed",
    "left_out_of_group", "unfairly_blamed", "condescending_tone", "gossiped_about", 
    "small_talk", "someone_online", "group_chat_active", "asked_personal_question", "long_voice_message",
    "professional_email", "formal_meeting", "stranger_eye_contact", "background_chatter", 
    "liked_my_post", "unfollowed_me", "typing_indicator_active", "read_receipt_on", "voice_call_ringing",
    "video_call_started", "emoji_reaction_received", "link_shared_with_me", 
    "missing_someone", "feeling_smothered", "social_battery_low"
]

# Special timestamp-based nodes (for need accumulation and habituation)
TIMESTAMP_KEYS = {
    "last_interaction_time": "social",    # Need accumulation: loneliness
    "raining_start_time": "environment",  # Habituation: rain desensitization
}

ALL_KEYS = BODY_KEYS + ENV_KEYS + SOCIAL_KEYS
assert len(ALL_KEYS) == TOTAL_LAYER1_NODES - 1, \
    f"Node count mismatch: {len(ALL_KEYS)} vs expected {TOTAL_LAYER1_NODES - 1}"
# Note: social has 14 regular keys + ignored_long_time is computed, total = 49 regular + 1 computed = 50


# ================================================================
# Layer 1 Sensor Reader
# ================================================================
class Layer1Sensors:
    """
    Reads sensor state from local JSON, outputs enhanced float tensor.

    Output shape=(TOTAL_LAYER1_NODES,)
    Range [0.0, inf) — mostly 0 or 1, but time-pressure can exceed 1.
    """

    def __init__(self, sensor_path: str = SENSOR_STATE_PATH,
                 memory_path: str = SHORT_TERM_MEMORY_PATH):
        self.sensor_path = sensor_path
        self.memory_path = memory_path
        self.last_output = None
        self.mood_valence = 0.0  # Synced from ShortTermMemory

    def _load_json(self, path: str) -> dict:
        """Safe JSON file loader."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"[Layer1] WARNING: Failed to load {path}: {e}")
            return {}

    def _compute_need_pressure(self, last_interaction_time) -> float:
        """
        Need pressure accumulation: loneliness increases monotonically with time.

        Formula: pressure = sqrt(hours_since_interaction)
        - 1 hour: 1.0
        - 4 hours: 2.0
        - 9 hours: 3.0
        - 16 hours: 4.0

        Uses square root to prevent unbounded growth while ensuring sufficient pressure.
        """
        if last_interaction_time is None:
            return 0.0

        now = time.time()
        elapsed_sec = max(0, now - last_interaction_time)
        elapsed_hours = elapsed_sec / 3600.0

        # Cap: max pressure = 1.0
        return min(1.0, math.sqrt(elapsed_hours) / 4.0)

    def _compute_habituation(self, start_time, halflife_hours: float = HABITUATION_HALFLIFE_HOURS) -> float:
        """
        Habituation: stimulus effect exponentially decays after prolonged exposure.

        Formula: factor = 2^(-elapsed_hours / halflife)
        - 0 hours: 1.0 (full effect)
        - 24 hours: 0.5 (half-life)
        - 48 hours: 0.25
        - 72 hours: 0.125
        """
        if start_time is None:
            return 1.0  # No start time, no decay

        now = time.time()
        elapsed_hours = max(0, now - start_time) / 3600.0

        return math.pow(2.0, -elapsed_hours / halflife_hours)

    def tick(self) -> np.ndarray:
        """
        Read JSON file and build enhanced Layer 1 output tensor.

        Returns:
            sensor_vector: shape=(TOTAL_LAYER1_NODES,)
        """
        sensor_data = self._load_json(self.sensor_path)
        memory_data = self._load_json(self.memory_path)

        # Update mood baseline
        self.mood_valence = memory_data.get("mood_valence", 0.0)

        output = np.zeros(TOTAL_LAYER1_NODES, dtype=np.float64)

        # --- Body/physiological nodes ---
        body = sensor_data.get("body", {})
        for i, key in enumerate(BODY_KEYS):
            output[i] = float(body.get(key, 0))

        # --- Environment nodes ---
        env = sensor_data.get("environment", {})
        offset = LAYER1_BODY_NODES
        for i, key in enumerate(ENV_KEYS):
            val = float(env.get(key, 0))

            # Habituation correction: if corresponding start_time field exists
            start_key = f"{key}_start_time"
            if start_key in TIMESTAMP_KEYS or f"{key.replace('is_', '')}_start_time" in env:
                # Try to get start time
                start_time = env.get(f"{key.replace('is_', '')}_start_time") or env.get(start_key)
                if start_time is not None and val > 0:
                    val *= self._compute_habituation(start_time)

            output[offset + i] = val

        # --- Social/context nodes ---
        social = sensor_data.get("social", {})
        offset = LAYER1_BODY_NODES + LAYER1_ENV_NODES

        # Special handling: ignored_long_time from timestamp for need pressure
        last_interaction = social.get("last_interaction_time")
        need_pressure = self._compute_need_pressure(last_interaction)

        for i, key in enumerate(SOCIAL_KEYS):
            if key == "ignored_long_time":
                # Replace binary switch with continuous pressure value
                output[offset + i] = need_pressure
            else:
                output[offset + i] = float(social.get(key, 0))

        # Last node reserved for global need pressure backup signal
        if TOTAL_LAYER1_NODES > len(ALL_KEYS):
            output[-1] = need_pressure

        # Overlay vital sign continuous base sensing (biological clock, hunger, breathing, etc.)
        self._compute_continuous_drives(output)

        self.last_output = output
        return output

    def _compute_continuous_drives(self, output: np.ndarray):
        """
        计算那些不需要外部事件fired、一直处于开机Status并随时间起伏的“连续感知”。
        Uses sine functions and real-world time to build the engine's baseline vitality.
        """
        from datetime import datetime
        now = datetime.now()
        hour = now.hour + now.minute / 60.0
        time_elapsed = time.time()

        all_keys_dict = {key: i for i, key in enumerate(ALL_KEYS)}

        def set_drive(key, val):
            if key in all_keys_dict:
                i = all_keys_dict[key]
                # Only overlay base fluctuation if not explicitly overridden (output[i] near 0)
                if output[i] < 0.01:
                    output[i] += max(0.0, min(1.0, val))

        # ----------------------------------------
        # 1. Circadian rhythm / Time of Day
        # ----------------------------------------
        if 6 <= hour <= 10:
            set_drive("groggy_morning", 1.0 - abs(hour - 8)/2.0)
            set_drive("early_morning", 1.0 - abs(hour - 8)/2.0)
            set_drive("natural_sunlight", 0.4)
        elif 11 <= hour <= 14:
            set_drive("midday", 1.0 - abs(hour - 12.5)/1.5)
            set_drive("natural_sunlight", 0.8)
            set_drive("high_energy", 0.5)
        elif 15 <= hour <= 18:
            set_drive("late_afternoon", 1.0 - abs(hour - 16.5)/1.5)
            set_drive("sunset_time", 1.0 - abs(hour - 18)/1.0)
            set_drive("natural_sunlight", 0.3)
            
        # --- Sleep rhythm: cosine curve, peak at 2 AM, trough at 10 AM ---
        # cos((hour - 2) / 24 * 2π) → 2:00 = 1.0, 14:00 = -1.0
        sleep_raw = math.cos((hour - 2.0) / 24.0 * 2.0 * math.pi)
        sleepiness = max(0.0, (sleep_raw + 1.0) / 2.0)  # normalize to [0, 1]
        # Afternoon dip (14:00-15:30)
        afternoon_dip = math.exp(-0.5 * ((hour - 14.5) / 0.8) ** 2) * 0.3
        sleepiness = min(1.0, sleepiness + afternoon_dip)

        if sleepiness > 0.3:
            set_drive("sleep_deprived", sleepiness * 0.7)
            set_drive("heavy_eyelids", sleepiness * 0.6)
            set_drive("overall_fatigue", sleepiness * 0.5)
        if sleepiness > 0.5:
            set_drive("yawning", sleepiness * 0.5)

        # Late night environment sensing
        if hour >= 22 or hour <= 5:
            night_depth = sleepiness
            set_drive("late_night", night_depth)
            set_drive("pitch_black", 0.6)
            set_drive("quiet_environment", 0.5)

        if 8 <= hour <= 18:
            set_drive("sunny_outside", 0.6)
            set_drive("bright_lighting", 0.5)

        # ----------------------------------------
        # 2. Biological oscillators — real clock-driven
        # ----------------------------------------

        # --- Hunger rhythm: 3 meals (8:00, 12:30, 18:30) ---
        # Hungry 1.5-2h before meals, not hungry after, using 3 Gaussian peaks
        meal_times = [8.0, 12.5, 18.5]  # 3 meal times
        hungry_val = 0.0
        for mt in meal_times:
            # Hungry before meals: peak 1h before mealtime, sigma=1.5h
            dist = abs(hour - mt)
            if dist > 12:
                dist = 24 - dist  # Wrap around midnight
            hungry_val = max(hungry_val, math.exp(-0.5 * ((dist + 1.0) / 1.5) ** 2))

        # Timestamp decay: if recently eaten, suppress hunger
        sensor_json = self._load_json(self.sensor_path)
        last_meal = sensor_json.get("_meta", {}).get("last_meal_time")
        if last_meal is not None:
            try:
                hours_since_meal = (time.time() - float(last_meal)) / 3600.0
                if hours_since_meal < 3.0:
                    meal_suppression = 1.0 - math.exp(-0.5 * (hours_since_meal / 1.5) ** 2)
                    hungry_val *= meal_suppression
            except (ValueError, TypeError):
                pass  # Invalid timestamp, ignore, fall back to pure rhythm

        full_idx = all_keys_dict.get("full_stomach")
        empty_idx = all_keys_dict.get("empty_stomach")
        is_full = (full_idx is not None and output[full_idx] > 0.5)
        is_empty = (empty_idx is not None and output[empty_idx] > 0.5)

        if not is_full:
            set_drive("empty_stomach", hungry_val * 0.8)
        if not is_empty and hungry_val > 0.6:
            set_drive("carb_craving", 0.5)

        # --- Thirst rhythm: real clock-driven, thirstier during day ---
        # 10:00, 14:00, 17:00, 21:00 four minor peaks
        thirst_times = [10.0, 14.0, 17.0, 21.0]
        thirsty_val = 0.0
        for tt in thirst_times:
            dist = abs(hour - tt)
            if dist > 12:
                dist = 24 - dist
            thirsty_val = max(thirsty_val, math.exp(-0.5 * (dist / 1.5) ** 2) * 0.7)

        set_drive("thirsty", thirsty_val * 0.6)
        if thirsty_val > 0.5:
            set_drive("dry_mouth", 0.4)

        # Breathing and micro-movements (minute-scale cycles)
        breath_val = (math.sin(time_elapsed / 60.0 * (2 * math.pi / 5.0)) + 1.0) / 2.0
        set_drive("shallow_breathing", breath_val * 0.3)
        set_drive("deep_breathing", (1.0 - breath_val) * 0.3)
        
        fidget_val = (math.sin(time_elapsed / 60.0 * (2 * math.pi / 12.0)) + 1.0) / 2.0
        set_drive("restless_legs", fidget_val * 0.3)
        set_drive("jaw_clenched", fidget_val * 0.2)
        set_drive("joint_stiffness", 0.1)

        # ----------------------------------------
        # 3. Background psychological constants
        # ----------------------------------------
        set_drive("background_chatter", 0.15)
        set_drive("white_noise_hum", 0.25)
        set_drive("familiar_place", 0.6)
        
        # (Social energy removed, pending social event tracking)

    def get_active_sensors(self) -> list:
        """Return list of currently active sensor names (for debugging)."""
        if self.last_output is None:
            return []
        active = []
        for i, val in enumerate(self.last_output):
            if val > 0.01:
                if i < len(ALL_KEYS):
                    active.append((ALL_KEYS[i], round(float(val), 3)))
                else:
                    active.append((f"node_{i}", round(float(val), 3)))
        return active

    def get_mood_valence(self) -> float:
        """Return current mood baseline value."""
        return self.mood_valence
