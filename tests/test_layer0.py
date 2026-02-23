"""
test_layer0.py — Layer 0 四擎噪声发生器单元测试
"""

import sys
import os
import numpy as np

# 确保可以导入 engine 包
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.layer0_noise import (
    PinkNoiseEngine, OUProcessEngine, HawkesEngine,
    MarkovChainEngine, Layer0Core, compute_circadian_multiplier,
)
from engine.config import (
    PINK_NOISE_NODES, OU_PROCESS_NODES, HAWKES_NODES,
    MARKOV_NODES, TOTAL_LAYER0_NODES, OU_MU, MARKOV_STATE_VALUES,
    CIRCADIAN_MIN_MULT, CIRCADIAN_MAX_MULT, HAWKES_MU0,
)


class TestPinkNoise:
    def test_output_shape(self):
        engine = PinkNoiseEngine()
        out = engine.tick()
        assert out.shape == (PINK_NOISE_NODES,), f"Expected ({PINK_NOISE_NODES},), got {out.shape}"

    def test_output_range(self):
        engine = PinkNoiseEngine()
        for _ in range(100):
            out = engine.tick()
            assert np.all(out >= -1.0) and np.all(out <= 1.0), "Pink noise out of [-1,1]"

    def test_temporal_correlation(self):
        """粉红噪声应有时间相关性：相邻 tick 的输出差异应较小。"""
        engine = PinkNoiseEngine()
        prev = engine.tick()
        diffs = []
        for _ in range(200):
            curr = engine.tick()
            diffs.append(np.mean(np.abs(curr - prev)))
            prev = curr
        avg_diff = np.mean(diffs)
        # 粉红噪声的逐步变化应远小于白噪声（白噪声无关，均差约 0.8）
        assert avg_diff < 0.5, f"Pink noise changes too abruptly, avg_diff={avg_diff}"


class TestOUProcess:
    def test_output_shape(self):
        engine = OUProcessEngine()
        out = engine.tick()
        assert out.shape == (OU_PROCESS_NODES,), f"Expected ({OU_PROCESS_NODES},), got {out.shape}"

    def test_mean_reversion(self):
        """OU 过程长期运行后，均值应趋近 tanh(μ)。"""
        engine = OUProcessEngine()
        # 运行 2000 步让其充分收敛
        for _ in range(2000):
            out = engine.tick()
        # 最后 500 步取平均
        outputs = []
        for _ in range(500):
            outputs.append(engine.tick())
        mean = np.mean(outputs)
        expected = np.tanh(OU_MU)  # mu=0 → tanh(0)=0
        assert abs(mean - expected) < 0.15, f"OU mean {mean} too far from {expected}"

    def test_output_bounded(self):
        """通过 tanh 压缩后应在 (-1, 1) 范围内。"""
        engine = OUProcessEngine()
        for _ in range(500):
            out = engine.tick()
            assert np.all(out > -1.0) and np.all(out < 1.0)


class TestHawkes:
    def test_output_shape(self):
        engine = HawkesEngine()
        out = engine.tick()
        assert out.shape == (HAWKES_NODES,), f"Expected ({HAWKES_NODES},), got {out.shape}"

    def test_mostly_silent(self):
        """大部分 tick 大部分节点应为 0（基础概率极低）。"""
        engine = HawkesEngine()
        total_fires = 0
        ticks = 100
        for _ in range(ticks):
            out = engine.tick()
            total_fires += np.sum(out > 0)
        fire_rate = total_fires / (ticks * HAWKES_NODES)
        # 基础概率 0.02，所以触发率不应过高
        assert fire_rate < 0.15, f"Hawkes firing too much: rate={fire_rate}"

    def test_self_excitation(self):
        """触发后下一个 tick 的强度应升高。"""
        engine = HawkesEngine()
        # 人为注入一次触发
        engine.history[0] = [1]
        engine.current_tick = 1
        intensity_after = engine._compute_intensity(0)
        # 应为 mu0 + alpha * exp(-beta * 0) → 但 dt=0 不会出现
        # 下一个 tick (current=2): mu0 + alpha * exp(-beta * 1)
        engine.current_tick = 2
        intensity = engine._compute_intensity(0)
        assert intensity > HAWKES_MU0, f"Self-excitation failed: {intensity} <= {HAWKES_MU0}"


class TestMarkovChain:
    def test_output_shape(self):
        engine = MarkovChainEngine()
        out = engine.tick()
        assert out.shape == (MARKOV_NODES,), f"Expected ({MARKOV_NODES},), got {out.shape}"

    def test_valid_values(self):
        """输出值应当只包含 MARKOV_STATE_VALUES 中定义的值。"""
        engine = MarkovChainEngine()
        valid = set(MARKOV_STATE_VALUES.tolist())
        for _ in range(50):
            out = engine.tick()
            unique = set(np.round(out, 4).tolist())
            assert unique.issubset(valid), f"Invalid values: {unique - valid}"

    def test_state_transitions(self):
        """运行足够多步后，各状态的平稳分布应接近理论值。"""
        engine = MarkovChainEngine()
        for _ in range(5000):
            engine.tick()
        # 统计各状态占比
        counts = np.bincount(engine.states, minlength=3)
        dist = counts / counts.sum()
        # 理论平稳分布（近似对称矩阵，应接近均匀）
        # 每个状态应 > 15%
        for i, p in enumerate(dist):
            assert p > 0.15, f"State {i} underrepresented: {p}"


class TestCircadian:
    def test_peak(self):
        """峰值时刻应接近最大值。"""
        mult = compute_circadian_multiplier(21.0)
        assert abs(mult - CIRCADIAN_MAX_MULT) < 0.01

    def test_trough(self):
        """谷底时刻 (peak + 12h) 应接近最小值。"""
        # peak=21, trough = 21-12 = 9? No, 正弦的最小值在 peak±12h
        trough_hour = (21.0 + 12.0) % 24.0  # = 9.0
        mult = compute_circadian_multiplier(trough_hour)
        assert abs(mult - CIRCADIAN_MIN_MULT) < 0.01

    def test_late_night_suppressed(self):
        """凌晨 3-4 点应被明显压制（低于峰值的一半）。"""
        mult = compute_circadian_multiplier(3.5)
        peak = compute_circadian_multiplier(21.0)
        assert mult < peak * 0.5, f"3:30 AM multiplier {mult} not sufficiently below peak {peak}"


class TestLayer0Core:
    def test_output_shape(self):
        core = Layer0Core(enable_circadian=False)
        out = core.tick()
        assert out.shape == (TOTAL_LAYER0_NODES,), \
            f"Expected ({TOTAL_LAYER0_NODES},), got {out.shape}"

    def test_with_circadian(self):
        """启用生物钟后，凌晨输出幅度应远小于晚间。"""
        core_night = Layer0Core(enable_circadian=True)
        out_night = core_night.tick(current_hour=3.0)

        core_evening = Layer0Core(enable_circadian=True)
        out_evening = core_evening.tick(current_hour=21.0)

        energy_night = np.mean(np.abs(out_night))
        energy_evening = np.mean(np.abs(out_evening))
        assert energy_night < energy_evening, \
            f"Night energy ({energy_night}) should be less than evening ({energy_evening})"

    def test_stats(self):
        """get_stats() 应返回有效的统计信息。"""
        core = Layer0Core()
        core.tick()
        stats = core.get_stats()
        assert stats["tick"] == 1
        assert "pink" in stats
        assert "ou" in stats
        assert "hawkes" in stats
        assert "markov" in stats
        assert stats["noise_vector_shape"] == (TOTAL_LAYER0_NODES,)


if __name__ == "__main__":
    # 简单的测试运行器
    import traceback
    test_classes = [TestPinkNoise, TestOUProcess, TestHawkes,
                    TestMarkovChain, TestCircadian, TestLayer0Core]
    passed = 0
    failed = 0
    for cls in test_classes:
        instance = cls()
        for method_name in dir(instance):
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
