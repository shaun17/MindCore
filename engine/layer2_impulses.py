"""
layer2_impulses.py — Layer 2: Subconscious Impulse Emergence Layer
Biomimetic Mind Engine

Core mechanism: LIF (Leaky Integrate-and-Fire) neuron model with semantic trace.

Data flow:
  Layer 1 (150 sensors) × Synapse_Matrix (150×150) → derived signal
  + Layer 0 (3000 noise) → random ignition energy
  + mood_valence → threshold modulation
  + LIF membrane → accumulated potential
  + semantic_trace → content-level topic continuity
  = membrane potential accumulates → exceeds threshold → impulse emerges!

Output: shape=(150,) impulse activation vector
"""

import os
import json
import numpy as np
from engine.config import (
    TOTAL_LAYER1_NODES, TOTAL_LAYER2_NODES, TOTAL_LAYER0_NODES,
    BURST_BASE_OFFSET, MEMORY_CONFIG_PATH,
)


# ================================================================
# 150 impulse node definitions
# ================================================================
IMPULSE_NAMES = [
    # 🍜 Food/Drink (18)
    "impulse_drink_water", "impulse_drink_coffee", "impulse_drink_boba", "impulse_eat_snack", "impulse_eat_fruit",
    "impulse_order_takeout", "impulse_cook_meal", "impulse_eat_sweets", "impulse_eat_spicy", "impulse_drink_alcohol",
    "impulse_make_tea", "impulse_eat_icecream", "impulse_drink_juice", "impulse_eat_chocolate", "impulse_drink_soda",
    "impulse_eat_hotpot", "impulse_try_new_restaurant", "impulse_chew_gum",

    # 🧍 Physical (15)
    "impulse_stretch", "impulse_go_bathroom", "impulse_wash_face", "impulse_change_clothes", "impulse_take_shower",
    "impulse_lie_down", "impulse_stand_up_walk", "impulse_rub_shoulders", "impulse_rub_eyes", "impulse_yawn",
    "impulse_deep_breath", "impulse_crack_knuckles", "impulse_get_some_sun", "impulse_foot_bath", "impulse_look_in_mirror",

    # 📱 Entertainment (25)
    "impulse_scroll_phone", "impulse_watch_shorts", "impulse_watch_movie", "impulse_binge_show", "impulse_watch_anime",
    "impulse_play_pc_game", "impulse_listen_music", "impulse_watch_stream", "impulse_online_shopping", "impulse_read_news",
    "impulse_watch_memes", "impulse_read_manga", "impulse_play_mobile_game", "impulse_watch_variety_show", "impulse_listen_podcast",
    "impulse_read_novel", "impulse_scroll_social_media", "impulse_watch_sports", "impulse_watch_documentary", "impulse_rewatch_old_movie",
    "impulse_find_new_music", "impulse_read_gossip", "impulse_watch_reviews", "impulse_look_at_old_photos", "impulse_browse_forums",

    # 📚 Study/Work (15)
    "impulse_learn_something_new", "impulse_read_book", "impulse_write_something", "impulse_organize_notes", "impulse_make_plan",
    "impulse_review_material", "impulse_memorize_vocab", "impulse_watch_tutorial", "impulse_practice_skill", "impulse_work_on_project",
    "impulse_make_todo_list", "impulse_organize_files", "impulse_research_topic", "impulse_learn_recipe", "impulse_watch_ted_talk",

    # 🏃 Exercise (15)
    "impulse_go_running", "impulse_go_to_gym", "impulse_do_yoga", "impulse_stretch_body", "impulse_go_cycling",
    "impulse_go_swimming", "impulse_play_ball_game", "impulse_go_hiking", "impulse_jump_rope", "impulse_do_pushups",
    "impulse_go_for_walk", "impulse_mobilize_joints", "impulse_check_weight", "impulse_check_health_data", "impulse_invite_workout",

    # 💬 Social (20)
    "impulse_chat_with_someone", "impulse_reply_messages", "impulse_post_moment", "impulse_check_friends_updates", "impulse_invite_dinner",
    "impulse_voice_call", "impulse_video_call", "impulse_share_meme", "impulse_complain_to_friend", "impulse_gossip",
    "impulse_greet_old_friend", "impulse_join_group_chat", "impulse_comment_post", "impulse_like_post", "impulse_send_sticker",
    "impulse_compliment_someone", "impulse_comfort_friend", "impulse_organize_gathering", "impulse_meet_new_people", "impulse_post_tweet",

    # 🏠 Daily Chores (17)
    "impulse_clean_room", "impulse_organize_desk", "impulse_do_laundry", "impulse_go_grocery", "impulse_charge_phone",
    "impulse_change_wallpaper", "impulse_organize_bookshelf", "impulse_take_out_trash", "impulse_open_window", "impulse_set_alarm",
    "impulse_check_weather", "impulse_pack_bag", "impulse_fix_something", "impulse_water_plants", "impulse_check_delivery",
    "impulse_pickup_package", "impulse_track_expenses",

    # 😌 Emotional (15)
    "impulse_zone_out", "impulse_sigh", "impulse_seek_quiet_alone", "impulse_get_fresh_air", "impulse_vent_emotions",
    "impulse_find_listener", "impulse_write_diary", "impulse_reminisce_past", "impulse_fantasize_future", "impulse_complain_life",
    "impulse_encourage_self", "impulse_treat_myself", "impulse_empty_mind", "impulse_meditate", "impulse_cry_a_bit",

    # 🎨 Creative (10)
    "impulse_take_photo", "impulse_draw_picture", "impulse_write_paragraph", "impulse_record_video", "impulse_do_crafts",
    "impulse_play_instrument", "impulse_sing_song", "impulse_design_something", "impulse_write_code", "impulse_write_poem"
]

assert len(IMPULSE_NAMES) == TOTAL_LAYER2_NODES, \
    f"Impulse count mismatch: {len(IMPULSE_NAMES)} vs {TOTAL_LAYER2_NODES}"


# ================================================================
# Stochastic Burst Parameters
# ================================================================
BURST_THRESHOLD = 1.5        # Instant burst threshold
BURST_REFRACTORY_TICKS = 600  # Refractory period after firing (seconds)

NOISE_GROUP_SIZE = TOTAL_LAYER0_NODES // TOTAL_LAYER2_NODES

MOOD_THRESHOLD_SCALE = 0.3

# Inertia parameters
CATEGORY_BOOST_STRENGTH = 0.15
CATEGORY_BOOST_HALFLIFE = 180.0

# LIF alias for tests
LIF_THRESHOLD = BURST_BASE_OFFSET

# Impulse category mapping (index ranges)
IMPULSE_CATEGORIES = {
    "food":         range(0, 18),
    "physical":     range(18, 33),
    "entertainment":range(33, 58),
    "study":        range(58, 73),
    "exercise":     range(73, 88),
    "social":       range(88, 108),
    "chores":       range(108, 125),
    "emotional":    range(125, 140),
    "creative":     range(140, 150),
}

IMPULSE_TO_CATEGORY = {}
for _cat, _idx_range in IMPULSE_CATEGORIES.items():
    for _idx in _idx_range:
        IMPULSE_TO_CATEGORY[_idx] = _cat

# Default MemoryConfig (used if MemoryConfig.json is missing/corrupt)
DEFAULT_MEMORY_CONFIG = {
    "enabled": True,
    "lif_leak_rate": 0.15,
    "lif_integration_strength": 3.0,
    "lif_reset_potential": -1.0,
    "semantic_trace_strength": 0.8,
    "semantic_trace_decay_rate": 0.05,
    "semantic_trace_min_weight": 0.1,
}

# Path for the cached 150×150 L2↔L2 semantic similarity matrix
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L2L2_MATRIX_PATH = os.path.join(_PROJECT_ROOT, "data", "Semantic_L2L2_Matrix.npy")


# ================================================================
# Layer 2 Impulse Engine
# ================================================================
class Layer2Impulses:
    """
    Stochastic Burst Engine with LIF membrane + semantic trace.

    Each tick:
    1. Instant base: synapse input (synapse_matrix.T @ sensor_vector)
    2. Instant perturbation: Layer 0 random noise (noise_coupling)
    3. LIF membrane: leaky integration of instant_power over time
    4. Semantic trace: content-level continuity via L2L2 similarity matrix
    5. Mood adjustment: threshold modulation by mood_valence
    6. Burst decision: sigmoid(membrane + trace - threshold) → dice roll → fire!
    """

    def __init__(self, synapse_matrix: np.ndarray = None):
        """
        Args:
            synapse_matrix: shape=(TOTAL_LAYER1_NODES, TOTAL_LAYER2_NODES)
                           Layer 1 → Layer 2 synapse weight matrix.
                           If None, random init is used (test mode).
        """
        self.num_impulses = TOTAL_LAYER2_NODES

        # Synapse matrix
        if synapse_matrix is not None:
            assert synapse_matrix.shape == (TOTAL_LAYER1_NODES, TOTAL_LAYER2_NODES), \
                f"Synapse matrix shape mismatch: {synapse_matrix.shape}"
            self.synapse_matrix = synapse_matrix
        else:
            self.synapse_matrix = self._create_random_synapse()

        # LIF state: membrane potential (now actively used)
        self.membrane = np.zeros(self.num_impulses, dtype=np.float64)
        self.refractory = np.zeros(self.num_impulses, dtype=np.int64)

        # Semantic trace: content-level topic continuity
        self.semantic_trace = np.zeros(self.num_impulses, dtype=np.float64)

        # Category-level inertia (preserved for backward compat)
        self.category_last_fired = {}  # {category_name: timestamp}

        # Load hot-reloadable memory config
        self.memory_config = self._load_memory_config()

        # L2↔L2 semantic similarity matrix (150×150, diagonal=0)
        self.l2l2_matrix = self._load_or_build_l2l2_matrix()

        # Outputs
        self.last_output = None
        self.last_fired = None

    # ----------------------------------------------------------------
    # Initialization helpers
    # ----------------------------------------------------------------

    def _create_random_synapse(self) -> np.ndarray:
        """Generate random sparse synapse matrix (test mode)."""
        matrix = np.random.randn(TOTAL_LAYER1_NODES, TOTAL_LAYER2_NODES) * 0.3
        mask = np.random.random((TOTAL_LAYER1_NODES, TOTAL_LAYER2_NODES)) > 0.7
        matrix *= mask
        return matrix.astype(np.float64)

    def _load_memory_config(self) -> dict:
        """Load MemoryConfig.json; fall back to defaults on any error."""
        try:
            with open(MEMORY_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            cfg = dict(DEFAULT_MEMORY_CONFIG)
            for k in DEFAULT_MEMORY_CONFIG:
                if k in data:
                    cfg[k] = data[k]
            return cfg
        except Exception:
            return dict(DEFAULT_MEMORY_CONFIG)

    def _load_or_build_l2l2_matrix(self) -> np.ndarray:
        """
        Load cached L2↔L2 semantic similarity matrix, or build it from scratch.

        Matrix properties:
        - shape: (TOTAL_LAYER2_NODES, TOTAL_LAYER2_NODES) = (150, 150)
        - diagonal: 0.0 (no self-excitation)
        - rows are min-weight-thresholded and row-normalized
        """
        if os.path.exists(L2L2_MATRIX_PATH):
            try:
                mat = np.load(L2L2_MATRIX_PATH)
                if mat.shape == (self.num_impulses, self.num_impulses):
                    return mat
            except Exception:
                pass

        mat = self._build_l2l2_matrix()
        try:
            np.save(L2L2_MATRIX_PATH, mat)
        except Exception:
            pass
        return mat

    def _build_l2l2_matrix(self) -> np.ndarray:
        """
        Build L2↔L2 semantic similarity matrix using text embeddings.
        Falls back to hash-mock embeddings if sentence-transformers not installed.
        """
        # Generate natural-language descriptions for each impulse
        descriptions = []
        for name in IMPULSE_NAMES:
            desc = name.replace("impulse_", "").replace("_", " ")
            descriptions.append(f"The urge and impulse to {desc}")

        # Attempt real embeddings; hash-mock otherwise
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("all-MiniLM-L6-v2")
            embeddings = model.encode(descriptions)
        except Exception:
            embeddings = []
            for text in descriptions:
                np.random.seed(abs(hash(text)) % (2 ** 32))
                embeddings.append(np.random.randn(384))
            embeddings = np.array(embeddings)

        # Compute cosine similarity matrix
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-8, norms)
        normed = embeddings / norms
        mat = normed @ normed.T  # (150, 150), values in [-1, 1]

        # Zero diagonal (no self-excitation)
        np.fill_diagonal(mat, 0.0)

        # Apply min-weight threshold: zero out weak links
        min_w = self.memory_config.get("semantic_trace_min_weight", 0.1)
        mat = np.where(mat > min_w, mat - min_w, 0.0)

        # Row-normalize to prevent cascading explosion
        row_sums = mat.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1.0, row_sums)
        mat = mat / row_sums

        return mat.astype(np.float64)

    # ----------------------------------------------------------------
    # Tick helpers
    # ----------------------------------------------------------------

    def _couple_noise(self, noise_vector: np.ndarray) -> np.ndarray:
        """
        Couple Layer 0's 3000-dim noise to 150 impulse nodes.
        Groups into 150 bins, takes the max per bin (preserves random spikes).
        """
        n = min(len(noise_vector), TOTAL_LAYER0_NODES)
        groups = TOTAL_LAYER2_NODES
        group_size = n // groups

        coupling = np.zeros(groups, dtype=np.float64)
        for i in range(groups):
            start = i * group_size
            end = start + group_size
            coupling[i] = np.max(noise_vector[start:end])

        return coupling

    def _spread_semantic_trace(self, fired_indices: np.ndarray):
        """
        Spread semantic activation from fired nodes to related nodes via L2L2 matrix.
        fired_indices: array of int indices that fired this tick.
        """
        if len(fired_indices) == 0:
            return
        strength = self.memory_config.get("semantic_trace_strength", 0.8)
        for idx in fired_indices:
            self.semantic_trace += self.l2l2_matrix[idx] * strength
        # Clip to prevent trace explosion
        np.clip(self.semantic_trace, 0.0, BURST_BASE_OFFSET, out=self.semantic_trace)

    # ----------------------------------------------------------------
    # Main tick
    # ----------------------------------------------------------------

    def tick(self, sensor_vector: np.ndarray, noise_vector: np.ndarray,
             mood_valence: float = 0.0) -> np.ndarray:
        """
        Execute one probabilistic burst decision tick.

        Core mechanism:
        1. Compute instant_power from synapse input + noise
        2. LIF: leak membrane, integrate instant_power, pin refractory nodes
        3. Decay semantic_trace
        4. Category-level inertia boost (category_last_fired, preserved)
        5. Compute fire_prob from sigmoid(membrane + trace - threshold)
        6. Mood & time modulation
        7. Dice roll → fire!
        8. Post-fire: reset membrane, spread semantic trace
        """
        output = np.zeros(self.num_impulses, dtype=np.float64)

        # 1. Instant base: sensor → synapse → Layer 2
        safe_sensor = np.clip(sensor_vector, 0.0, 10.0)
        synapse_input = safe_sensor @ self.synapse_matrix  # shape=(150,)
        synapse_input = np.nan_to_num(synapse_input, nan=0.0, posinf=10.0, neginf=-10.0)

        # 2. Instant perturbation: Layer 0 noise
        noise_coupling = self._couple_noise(noise_vector)  # shape=(150,)

        # 3. Instant activation strength (baseline, preserved)
        instant_power = synapse_input * 0.3 + noise_coupling * 0.3

        # 4. Refractory: zero out firing probability for cooling nodes
        in_refractory = self.refractory > 0
        self.refractory[in_refractory] -= 1

        # ---- LIF membrane update ----
        cfg = self.memory_config
        lif_enabled = cfg.get("enabled", True)

        if lif_enabled:
            leak_rate    = cfg["lif_leak_rate"]
            integ_str    = cfg["lif_integration_strength"]
            reset_pot    = cfg["lif_reset_potential"]
            decay_rate   = cfg["semantic_trace_decay_rate"]

            # Leak: membrane decays toward 0 each tick
            self.membrane *= (1.0 - leak_rate)

            # Integrate: non-refractory nodes accumulate instant_power
            self.membrane += instant_power * integ_str * (~in_refractory)

            # Pin refractory nodes at reset_potential
            self.membrane[in_refractory] = reset_pot

            # Clip to prevent saturation (anti-explode)
            np.clip(self.membrane, reset_pot, BURST_BASE_OFFSET + 5.0, out=self.membrane)

            # Semantic trace decay
            self.semantic_trace *= (1.0 - decay_rate)

        # 4.5 Category-level inertia (preserved, untouched)
        import time as _time
        import math as _math
        now_ts = _time.time()
        for cat, last_ts in self.category_last_fired.items():
            elapsed = now_ts - last_ts
            decay = _math.pow(0.5, elapsed / CATEGORY_BOOST_HALFLIFE)
            boost = CATEGORY_BOOST_STRENGTH * decay
            if boost > 0.001 and cat in IMPULSE_CATEGORIES:
                for idx in IMPULSE_CATEGORIES[cat]:
                    if not in_refractory[idx]:
                        instant_power[idx] += boost

        # 5. Compute fire_prob
        if lif_enabled:
            # Effective drive = membrane + semantic trace
            effective = self.membrane + self.semantic_trace
            # Zero out refractory nodes entirely
            effective[in_refractory] = -999.0
            fire_prob = 1.0 / (1.0 + np.exp(-(effective - BURST_BASE_OFFSET)))
        else:
            # Disabled: fall back to pure instant_power (original behaviour)
            ip_masked = instant_power.copy()
            ip_masked[in_refractory] = -999.0
            fire_prob = 1.0 / (1.0 + np.exp(-(ip_masked - BURST_BASE_OFFSET)))

        # 6. Mood modulation
        if mood_valence < 0:
            fire_prob[:35] *= (1.0 + abs(mood_valence))
            fire_prob[35:70] *= max(0.3, 1.0 - abs(mood_valence))
        elif mood_valence > 0:
            fire_prob[35:70] *= (1.0 + mood_valence)
            fire_prob[:35] *= max(0.3, 1.0 - mood_valence)

        # 6.5 Time-period presets
        import time as pytime
        from datetime import datetime
        hour = datetime.fromtimestamp(pytime.time()).hour + datetime.fromtimestamp(pytime.time()).minute / 60.0

        time_weights = np.ones(self.num_impulses, dtype=np.float64)

        if 6 <= hour < 9:
            time_weights[IMPULSE_NAMES.index("impulse_drink_coffee")] = 2.0
            time_weights[IMPULSE_NAMES.index("impulse_stretch")] = 2.0
            time_weights[IMPULSE_NAMES.index("impulse_drink_alcohol")] = 0.05
            time_weights[IMPULSE_NAMES.index("impulse_play_pc_game")] = 0.2
            time_weights[IMPULSE_NAMES.index("impulse_binge_show")] = 0.2
        elif 9 <= hour < 17:
            time_weights[IMPULSE_NAMES.index("impulse_learn_something_new")] = 1.5
            time_weights[IMPULSE_NAMES.index("impulse_work_on_project")] = 1.5
            time_weights[IMPULSE_NAMES.index("impulse_drink_coffee")] = 1.5
            time_weights[IMPULSE_NAMES.index("impulse_drink_alcohol")] = 0.1
        elif 17 <= hour < 21:
            time_weights[IMPULSE_NAMES.index("impulse_go_running")] = 1.5
            time_weights[IMPULSE_NAMES.index("impulse_go_to_gym")] = 1.5
            time_weights[IMPULSE_NAMES.index("impulse_order_takeout")] = 1.5
            time_weights[IMPULSE_NAMES.index("impulse_cook_meal")] = 1.5
        elif 21 <= hour < 24:
            time_weights[IMPULSE_NAMES.index("impulse_play_pc_game")] = 2.0
            time_weights[IMPULSE_NAMES.index("impulse_play_mobile_game")] = 2.0
            time_weights[IMPULSE_NAMES.index("impulse_binge_show")] = 2.0
            time_weights[IMPULSE_NAMES.index("impulse_drink_coffee")] = 0.1
            time_weights[IMPULSE_NAMES.index("impulse_drink_alcohol")] = 1.5
        elif 0 <= hour < 6:
            time_weights[IMPULSE_NAMES.index("impulse_fantasize_future")] = 2.0
            time_weights[IMPULSE_NAMES.index("impulse_reminisce_past")] = 2.0
            time_weights[IMPULSE_NAMES.index("impulse_complain_life")] = 2.0
            time_weights[IMPULSE_NAMES.index("impulse_eat_snack")] = 1.5
            time_weights[IMPULSE_NAMES.index("impulse_play_pc_game")] = 1.5
            time_weights[IMPULSE_NAMES.index("impulse_go_running")] = 0.01
            time_weights[IMPULSE_NAMES.index("impulse_go_to_gym")] = 0.01

        fire_prob *= time_weights

        # 7. Dice roll!
        dice = np.random.random(self.num_impulses)
        fired = dice < fire_prob

        # Output intensity: use effective when LIF enabled, else instant_power
        if lif_enabled:
            output[fired] = np.maximum(effective[fired], 1.0)
        else:
            output[fired] = np.maximum(instant_power[fired], 1.0)

        # 8. Post-fire: reset membrane, spread semantic trace, set refractory
        fired_indices = np.where(fired)[0]
        if lif_enabled and len(fired_indices) > 0:
            reset_pot = cfg["lif_reset_potential"]
            self.membrane[fired] = reset_pot
            self._spread_semantic_trace(fired_indices)

        self.refractory[fired] = BURST_REFRACTORY_TICKS

        # Update category-level inertia (preserved)
        for i in fired_indices:
            cat = IMPULSE_TO_CATEGORY.get(int(i))
            if cat:
                self.category_last_fired[cat] = now_ts

        # Store state for introspection
        self.last_output = output
        self.last_fired = fired
        self.instant_power = instant_power
        self.fire_prob = fire_prob

        return output

    # ----------------------------------------------------------------
    # Introspection
    # ----------------------------------------------------------------

    def get_fired_impulses(self) -> list:
        """Return list of impulses that fired this tick."""
        if self.last_fired is None:
            return []
        result = []
        for i, fired in enumerate(self.last_fired):
            if fired:
                result.append({
                    "index": i,
                    "name": IMPULSE_NAMES[i],
                    "intensity": round(float(self.last_output[i]), 4),
                })
        return result

    def get_membrane_state(self) -> dict:
        """
        Return detailed state snapshot for debugging/monitoring.
        Backward-compatible: all old keys preserved; new keys added.
        """
        if not hasattr(self, "instant_power"):
            return {}

        top_indices = np.argsort(self.fire_prob)[-3:][::-1]
        top_simmering = []
        for idx in top_indices:
            top_simmering.append({
                "name": IMPULSE_NAMES[idx],
                "prob": float(self.fire_prob[idx]),
                "power": float(self.instant_power[idx])
            })

        state = {
            # Original keys (preserved for backward compat)
            "max_instant_power": round(float(np.max(self.instant_power)), 4),
            "mean_instant_power": round(float(np.mean(self.instant_power)), 4),
            "num_near_burst_threshold": int(np.sum(self.instant_power > BURST_THRESHOLD * 0.8)),
            "num_in_refractory": int(np.sum(self.refractory > 0)),
            "top_simmering_impulses": top_simmering,
            # Backward-compat alias
            "max_potential": round(float(np.max(self.instant_power)), 4),
            # New LIF/trace keys
            "max_membrane": round(float(np.max(self.membrane)), 4),
            "mean_membrane": round(float(np.mean(self.membrane)), 4),
            "max_trace": round(float(np.max(self.semantic_trace)), 4),
            "mean_trace": round(float(np.mean(self.semantic_trace)), 4),
            "lif_enabled": bool(self.memory_config.get("enabled", True)),
        }
        return state

    def reset(self):
        self.membrane = np.zeros(self.num_impulses, dtype=np.float64)
        self.semantic_trace = np.zeros(self.num_impulses, dtype=np.float64)
        self.refractory = np.zeros(self.num_impulses, dtype=np.int64)
        self.category_last_fired = {}
        self.last_output = None
        self.last_fired = None
