"""
main.py — 仿生情感心智引擎 (Biomimetic Mind Engine) 入口
Phase 1 MVP: 完整五层管道演示

运行方式：
    python3 main.py
"""

import time
import json
import numpy as np
from datetime import datetime
from engine.engine_loop import MindEngine
from engine.config import TOTAL_LAYER0_NODES, SENSOR_STATE_PATH, SHORT_TERM_MEMORY_PATH


def print_header():
    print()
    print("=" * 70)
    print("  🧠 仿生情感心智引擎 — 完整五层管道实时演示")
    print("  Biomimetic Mind Engine — Full 5-Layer Pipeline Demo")
    print("=" * 70)
    print()


def print_tick(result: dict):
    """格式化打印每个 tick 的状态。"""
    t = result["tick"]
    ts = result["timestamp"][:19]
    l0 = result["layer0"]
    l1 = result["layer1"]
    l2 = result["layer2"]
    l3 = result["layer3"]
    l4 = result["layer4"]

    # 分隔线
    print(f"{'─' * 70}")
    print(f"  ⏱  Tick {t:03d} | {ts} | 🌙 Circadian: {l0['circadian']:.3f}")

    # Layer 1
    if l1["active_count"] > 0:
        sensors_str = ", ".join([f"{s[0]}={s[1]}" for s in l1["active_sensors"]])
        print(f"  📡 L1 感知 | {l1['active_count']} 激活 | {sensors_str}")
        print(f"  💭 心境    | mood_valence = {l1['mood_valence']:+.4f}")
    else:
        print(f"  📡 L1 感知 | 静默 (无激活)")

    # Layer 2
    if l2["fired_count"] > 0:
        impulse_str = ", ".join(l2["fired"][:3])
        print(f"  ⚡ L2 冲动 | {l2['fired_count']} 触发 | {impulse_str}")
    else:
        membrane = l2["membrane"]
        print(f"  ⚡ L2 冲动 | 静默 | 最高膜电位: {membrane['max_potential']:.3f} | 近阈值: {membrane['num_near_threshold']}")

    # Layer 3
    if l3["winner_count"] > 0:
        winner_str = " + ".join(l3["winners"])
        print(f"  🧬 L3 性格 | 胜出: {winner_str} (从 {l3['candidates']} 候选中)")
    else:
        print(f"  🧬 L3 性格 | 无冲动通过闸门")

    # Layer 4
    if l4.get("should_speak"):
        intensity = l4["intensity_level"]["level_name"]
        primary = l4["impulses"][0]["name"] if l4["impulses"] else "?"
        print(f"  📢 L4 输出 | ⚠️  行动! | 烈度: {intensity.upper()} | 冲动: {primary}")
        if l4.get("system_prompt_injection"):
            # 只打印前两行
            lines = l4["system_prompt_injection"].split("\n")[:3]
            for line in lines:
                print(f"  │ {line}")
    else:
        print(f"  📢 L4 输出 | 😶 静默 (无需说话)")


def on_speak(output: dict):
    """当 AI 决定说话时的回调。"""
    print()
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║  🗣️  AI 决定说话了！                         ║")
    intensity = output["intensity_level"]["level_name"]
    name = output["impulses"][0]["name"] if output["impulses"] else "?"
    print(f"  ║  冲动: {name:<35s}  ║")
    print(f"  ║  烈度: {intensity:<35s}  ║")
    print("  ╚══════════════════════════════════════════════╝")
    print()


def main():
    print_header()

    # ── 场景设置：模拟"深夜 + 缺觉 + 被冷落3小时" ──
    print("[📝 场景设置]")
    print("  激活传感器: sleep_deprived=1, late_night=1, eye_fatigue=1")
    print("  社交状态:   last_interaction_time = 3小时前")
    print("  心境底色:   mood_valence = -0.4 (轻度负面)")
    print()

    # 修改 Sensor_State.json
    with open(SENSOR_STATE_PATH, "r", encoding="utf-8") as f:
        sensor = json.load(f)
    sensor["body"]["sleep_deprived"] = 1
    sensor["body"]["eye_fatigue"] = 1
    sensor["environment"]["late_night"] = 1
    sensor["social"]["last_interaction_time"] = time.time() - 3 * 3600
    with open(SENSOR_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(sensor, f, ensure_ascii=False, indent=4)

    # 修改 ShortTermMemory.json
    with open(SHORT_TERM_MEMORY_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "mood_valence": -0.4,
            "unresolved_events": [
                {"type": "被冷落", "time": time.time() - 3600, "is_unresolved": True}
            ]
        }, f, ensure_ascii=False, indent=2)

    # ── 初始化引擎 ──
    engine = MindEngine(enable_circadian=True, save_outputs=True)

    # ── 运行 20 ticks ──
    num_ticks = 20
    print(f"[🚀 启动] 运行 {num_ticks} ticks (每 tick 0.5s 加速演示)\n")

    spoke_ticks = []

    for i in range(num_ticks):
        result = engine.tick()
        print_tick(result)

        if result["layer4"].get("should_speak"):
            on_speak(result["layer4"])
            spoke_ticks.append(result["tick"])

        time.sleep(0.5)  # 加速演示

    # ── 总结 ──
    print()
    print("=" * 70)
    summary = engine.get_summary()
    print(f"  ✅ 演示完成")
    print(f"  📊 总 ticks: {summary['total_ticks']}")
    print(f"  ⚡ 总冲动触发: {summary['total_impulse_fires']}")
    print(f"  🗣️  说话次数: {len(spoke_ticks)}")
    if spoke_ticks:
        print(f"  📢 说话发生在 tick: {spoke_ticks}")
    print(f"  🧬 性格轮廓: {summary['personality_profile']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
