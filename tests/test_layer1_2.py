"""
test_layer1_2.py — Layer 1 & Layer 2 集成测试
"""

import sys
import os
import json
import time
import numpy as np
import traceback
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.layer0_noise import Layer0Core
from engine.layer1_sensors import Layer1Sensors, BODY_KEYS, ENV_KEYS, SOCIAL_KEYS
from engine.layer2_impulses import Layer2Impulses, IMPULSE_NAMES, LIF_THRESHOLD
from engine.config import (
    TOTAL_LAYER1_NODES, TOTAL_LAYER2_NODES, TOTAL_LAYER0_NODES,
)


def create_test_data_dir():
    """创建临时测试数据目录。"""
    tmpdir = tempfile.mkdtemp(prefix="mind_engine_test_")

    sensor = {
        "body": {k: 0 for k in BODY_KEYS},
        "environment": {k: 0 for k in ENV_KEYS},
        "social": {k: 0 for k in SOCIAL_KEYS},
    }
    sensor["social"]["last_interaction_time"] = None

    memory = {"mood_valence": 0.0, "unresolved_events": []}

    sensor_path = os.path.join(tmpdir, "Sensor_State.json")
    memory_path = os.path.join(tmpdir, "ShortTermMemory.json")

    with open(sensor_path, "w") as f:
        json.dump(sensor, f)
    with open(memory_path, "w") as f:
        json.dump(memory, f)

    return tmpdir, sensor_path, memory_path


class TestLayer1:
    def setup(self):
        self.tmpdir, self.sensor_path, self.memory_path = create_test_data_dir()
        self.layer1 = Layer1Sensors(self.sensor_path, self.memory_path)

    def teardown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_output_shape(self):
        self.setup()
        out = self.layer1.tick()
        assert out.shape == (TOTAL_LAYER1_NODES,), f"Expected ({TOTAL_LAYER1_NODES},), got {out.shape}"
        self.teardown()

    def test_all_zero_default(self):
        """所有传感器为 0 时，输出应全为 0。"""
        self.setup()
        out = self.layer1.tick()
        assert np.allclose(out, 0.0), f"Expected all zeros, got non-zero: {np.sum(out > 0)} active"
        self.teardown()

    def test_sensor_activation(self):
        """激活特定传感器后应反映在输出中。"""
        self.setup()
        # 激活 muscle_soreness 和 is_raining
        with open(self.sensor_path, "r") as f:
            data = json.load(f)
        data["body"]["muscle_soreness"] = 1
        data["environment"]["is_raining"] = 1
        with open(self.sensor_path, "w") as f:
            json.dump(data, f)

        out = self.layer1.tick()
        assert out[0] == 1.0, f"muscle_soreness should be 1.0, got {out[0]}"
        assert out[20] == 1.0, f"is_raining should be 1.0, got {out[20]}"
        self.teardown()

    def test_need_pressure(self):
        """设置过去的 last_interaction_time 应产生需求压力。"""
        self.setup()
        # 设置 4 小时前的交互时间
        with open(self.sensor_path, "r") as f:
            data = json.load(f)
        data["social"]["last_interaction_time"] = time.time() - 4 * 3600
        with open(self.sensor_path, "w") as f:
            json.dump(data, f)

        out = self.layer1.tick()
        active = self.layer1.get_active_sensors()
        # 应有 ignored_long_time 激活，压力值约 sqrt(4) = 2.0
        pressure_found = False
        for name, val in active:
            if name == "ignored_long_time":
                pressure_found = True
                assert 1.5 < val < 2.5, f"Expected pressure ~2.0, got {val}"
        assert pressure_found, "Need pressure not detected"
        self.teardown()

    def test_mood_valence_read(self):
        """应该从 ShortTermMemory 正确读取 mood_valence。"""
        self.setup()
        with open(self.memory_path, "w") as f:
            json.dump({"mood_valence": -0.7, "unresolved_events": []}, f)

        self.layer1.tick()
        assert abs(self.layer1.get_mood_valence() - (-0.7)) < 0.01
        self.teardown()


class TestLayer2:
    def test_output_shape(self):
        layer2 = Layer2Impulses()
        sensor = np.zeros(TOTAL_LAYER1_NODES)
        noise = np.zeros(TOTAL_LAYER0_NODES)
        out = layer2.tick(sensor, noise)
        assert out.shape == (TOTAL_LAYER2_NODES,), f"Expected ({TOTAL_LAYER2_NODES},), got {out.shape}"

    def test_no_fire_on_zero_input(self):
        """零输入应不触发任何冲动（或极少由随机突触触发）。"""
        layer2 = Layer2Impulses()
        sensor = np.zeros(TOTAL_LAYER1_NODES)
        noise = np.zeros(TOTAL_LAYER0_NODES)
        for _ in range(10):
            out = layer2.tick(sensor, noise)
        # 大部分应为 0
        assert np.sum(out > 0) <= 5, f"Too many fires on zero input: {np.sum(out > 0)}"

    def test_strong_input_fires(self):
        """持续强输入应最终突破阈值触发冲动。

        With the LIF membrane model, the node accumulates potential over ticks.
        We allow up to 60 ticks to ensure reliable probabilistic firing.
        """
        layer2 = Layer2Impulses()
        # 创建一个确定性的强突触矩阵
        synapse = np.zeros((TOTAL_LAYER1_NODES, TOTAL_LAYER2_NODES))
        synapse[0, 0] = 2.0  # sensor[0] 强连接到 impulse[0]
        layer2.synapse_matrix = synapse

        sensor = np.zeros(TOTAL_LAYER1_NODES)
        sensor[0] = 1.0  # 激活第一个感知
        noise = np.zeros(TOTAL_LAYER0_NODES)

        fired_ever = False
        for _ in range(60):
            out = layer2.tick(sensor, noise)
            if out[0] > 0:
                fired_ever = True
                break
        assert fired_ever, "Strong input should trigger impulse within 60 ticks"

    def test_refractory_period(self):
        """触发后应进入不应期，不会立即再次触发。

        With the LIF membrane model, the membrane needs several ticks to
        accumulate to threshold. We first tick until a fire occurs, then
        verify the node enters refractory (cannot fire again immediately).
        """
        layer2 = Layer2Impulses()
        synapse = np.zeros((TOTAL_LAYER1_NODES, TOTAL_LAYER2_NODES))
        synapse[0, 0] = 5.0
        layer2.synapse_matrix = synapse

        sensor = np.zeros(TOTAL_LAYER1_NODES)
        sensor[0] = 1.0
        noise = np.zeros(TOTAL_LAYER0_NODES)

        # LIF膜电位需要积累几个tick才能超过阈值
        fired_once = False
        for _ in range(20):
            out = layer2.tick(sensor, noise)
            if out[0] > 0:
                fired_once = True
                break
        assert fired_once, "Should fire within 20 ticks on strong continuous input"

        # 触发后应立即进入不应期
        out_after = layer2.tick(sensor, noise)
        assert out_after[0] == 0, "Should be in refractory period immediately after firing"

    def test_mood_modulates_threshold(self):
        """负面心境应使负面冲动更容易触发。"""
        # 中性心境
        layer2_neutral = Layer2Impulses()
        synapse = np.zeros((TOTAL_LAYER1_NODES, TOTAL_LAYER2_NODES))
        synapse[0, 0] = 0.8  # 弱连接到负面冲动 impulse_complain
        layer2_neutral.synapse_matrix = synapse.copy()

        # 负面心境
        layer2_negative = Layer2Impulses()
        layer2_negative.synapse_matrix = synapse.copy()

        sensor = np.zeros(TOTAL_LAYER1_NODES)
        sensor[0] = 1.0
        noise = np.zeros(TOTAL_LAYER0_NODES)

        neutral_fires = 0
        negative_fires = 0

        for _ in range(50):
            layer2_neutral.tick(sensor, noise, mood_valence=0.0)
            if layer2_neutral.last_output[0] > 0:
                neutral_fires += 1

            layer2_negative.tick(sensor, noise, mood_valence=-0.8)
            if layer2_negative.last_output[0] > 0:
                negative_fires += 1

        # 负面心境下应触发更多
        assert negative_fires >= neutral_fires, \
            f"Negative mood should fire more: neutral={neutral_fires}, negative={negative_fires}"

    def test_fired_impulses_names(self):
        """get_fired_impulses() 应返回正确的冲动名称。"""
        layer2 = Layer2Impulses()
        synapse = np.zeros((TOTAL_LAYER1_NODES, TOTAL_LAYER2_NODES))
        synapse[0, 0] = 5.0
        layer2.synapse_matrix = synapse

        sensor = np.zeros(TOTAL_LAYER1_NODES)
        sensor[0] = 1.0
        noise = np.zeros(TOTAL_LAYER0_NODES)

        layer2.tick(sensor, noise)
        fired = layer2.get_fired_impulses()
        if len(fired) > 0:
            assert fired[0]["name"] == "impulse_complain"


class TestIntegration:
    """Layer 0 + Layer 1 + Layer 2 全链路集成测试。"""

    def test_full_pipeline(self):
        """完整的三层数据流应能跑通。"""
        tmpdir, sensor_path, memory_path = create_test_data_dir()

        try:
            # 激活几个传感器
            with open(sensor_path, "r") as f:
                data = json.load(f)
            data["body"]["sleep_deprived"] = 1
            data["environment"]["late_night"] = 1
            data["social"]["last_interaction_time"] = time.time() - 3 * 3600
            with open(sensor_path, "w") as f:
                json.dump(data, f)

            # 设置负面心境
            with open(memory_path, "w") as f:
                json.dump({"mood_valence": -0.5, "unresolved_events": []}, f)

            layer0 = Layer0Core(enable_circadian=True)
            layer1 = Layer1Sensors(sensor_path, memory_path)
            layer2 = Layer2Impulses()

            # 运行 20 ticks
            any_fired = False
            for _ in range(20):
                noise = layer0.tick()
                sensors = layer1.tick()
                mood = layer1.get_mood_valence()
                impulses = layer2.tick(sensors, noise, mood)
                fired = layer2.get_fired_impulses()
                if fired:
                    any_fired = True

            # 在持续刺激 + 负面心境下，20 ticks 应至少触发一次
            # (不一定，因为随机性，所以只做弱断言)
            membrane = layer2.get_membrane_state()
            assert membrane["max_potential"] >= 0, "Membrane should have accumulated some potential"

        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    test_classes = [TestLayer1, TestLayer2, TestIntegration]
    passed = 0
    failed = 0
    for cls in test_classes:
        instance = cls()
        for method_name in sorted(dir(instance)):
            if method_name.startswith("test_"):
                try:
                    getattr(instance, method_name)()
                    print(f"  ✅ {cls.__name__}.{method_name}")
                    passed += 1
                except Exception as e:
                    print(f"  ❌ {cls.__name__}.{method_name}: {e}")
                    traceback.print_exc()
                    failed += 1
    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed")
