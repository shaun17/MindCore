"""
engine_supervisor.py — 引擎守护进程 (Engine Daemon)
仿生情感心智引擎 (Biomimetic Mind Engine)

作为独立进程持续运行，每隔设定 TICK_INTERVAL_SEC 执行一次五层管道。
只有在冲动突破阈值 (should_speak=True) 时才将结果持久化，
通知 Node.js 端的观察者发起主动对话。
"""

import time
import os
import json
import signal
import sys
from engine.config import TICK_INTERVAL_SEC, OUTPUT_DIR
from engine.engine_loop import MindEngine

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)

# MindCore 状态文件（供 OpenClaw Agent 读取）
STATUS_FILE = os.path.join(os.path.dirname(__file__), "mindcore_status.json")

class Supervisor:
    def __init__(self):
        self.running = True
        self.engine = MindEngine(enable_circadian=True, save_outputs=True)
        self.start_time = time.time()
        self.last_burst_name = None
        self.last_burst_tick = 0
        
        # 状态衰减表：key → 过期秒数
        self.decay_rules = {
            "heart_racing": 7200,        # 2小时
            "adrenaline_spike": 3600,    # 1小时
            "post_workout_high": 7200,   # 2小时
            "muscle_soreness": 172800,   # 48小时
            "full_stomach": 10800,       # 3小时
            "caffeine_high": 14400,      # 4小时
            "just_praised": 7200,        # 2小时
            "just_criticized": 14400,    # 4小时
            "sugar_crash": 3600,         # 1小时
            "jaw_clenched": 3600,        # 1小时
            "restless_legs": 3600,       # 1小时
            "joint_stiffness": 7200,     # 2小时
        }
        self.decay_timestamps = {}  # key → 设置时的时间戳
        self.sensor_file = os.path.join(os.path.dirname(__file__), "data", "Sensor_State.json")
        self._init_decay_tracking()
        
        # 捕捉 Ctrl-C 优雅退出
        signal.signal(signal.SIGINT, self.shutdown)
        signal.signal(signal.SIGTERM, self.shutdown)

    def _init_decay_tracking(self):
        """启动时扫描当前非零的可衰减状态，开始计时"""
        try:
            with open(self.sensor_file) as f:
                data = json.load(f)
            for cat in ['body', 'environment', 'social']:
                for k, v in data.get(cat, {}).items():
                    if k in self.decay_rules and isinstance(v, (int, float)) and v > 0:
                        self.decay_timestamps[k] = time.time()
        except Exception:
            pass

    def _check_decay(self):
        """检查并清除过期的状态"""
        now = time.time()
        expired = []
        for k, set_at in self.decay_timestamps.items():
            if now - set_at >= self.decay_rules[k]:
                expired.append(k)
        if not expired:
            return
        try:
            with open(self.sensor_file) as f:
                data = json.load(f)
            for k in expired:
                for cat in ['body', 'environment', 'social']:
                    if k in data.get(cat, {}):
                        data[cat][k] = 0
                        break
                del self.decay_timestamps[k]
                print(f"[Decay] ⏰ {k} 已过期，自动归零")
            with open(self.sensor_file, 'w') as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"[Decay] 错误: {e}")

    def _track_sensor_changes(self):
        """检测新设置的可衰减状态，开始计时"""
        try:
            with open(self.sensor_file) as f:
                data = json.load(f)
            for cat in ['body', 'environment', 'social']:
                for k, v in data.get(cat, {}).items():
                    if k in self.decay_rules:
                        if isinstance(v, (int, float)) and v > 0 and k not in self.decay_timestamps:
                            self.decay_timestamps[k] = time.time()
                        elif (not isinstance(v, (int, float)) or v == 0) and k in self.decay_timestamps:
                            del self.decay_timestamps[k]
        except Exception:
            pass

    def _write_status(self, total_ticks, result):
        """写入实时状态文件供调试查看"""
        uptime_sec = time.time() - self.start_time
        
        # 提取更丰富的内部状态
        mood_valence = result["layer1"]["mood_valence"]
        membrane = result["layer2"]["membrane"]
        top_simmering = membrane.get("top_simmering_impulses", [])
        
        status = {
            "name": "MindCore",
            "version": "0.1.1",
            "status": "running",
            "tick": total_ticks,
            "uptime_minutes": round(uptime_sec / 60, 1),
            "current_mood_valence": round(mood_valence, 4),
            "total_bursts": self.engine.total_fires,
            "avg_bursts_per_hour": round(self.engine.total_fires / max(uptime_sec / 3600, 0.01), 1),
            "top_simmering_thoughts": top_simmering,
            "last_burst": {
                "name": self.last_burst_name,
                "tick": self.last_burst_tick
            },
            "engine_health": "ok",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        }
        try:
            with open(STATUS_FILE, 'w') as f:
                json.dump(status, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
        
    def shutdown(self, signum, frame):
        print("\n[Supervisor] 收到了终止信号，正在安全关闭...")
        self.running = False
        
    def run(self):
        print("=========================================================")
        print("  🧠 MindCore Supervisor (Subconscious Daemon) 已启动")
        print(f"  频率: {TICK_INTERVAL_SEC} 秒 / Tick")
        print(f"  监听: {OUTPUT_DIR} (仅当有冲动突破阈值时写入)")
        print(f"  状态: {STATUS_FILE}")
        print("=========================================================\n")
        
        # 清理旧的输出文件，避免下次启动时污染
        for f in os.listdir(OUTPUT_DIR):
            if f.endswith(".json"):
                try:
                    os.remove(os.path.join(OUTPUT_DIR, f))
                except Exception:
                    pass
                    
        total_ticks = 0
        last_speak_tick = -1
        
        while self.running:
            try:
                start_time = time.time()
                
                # Check for config updates from the LLM (Chat-Driven Config)
                config_cmd_file = os.path.join(OUTPUT_DIR, "config_cmd.json")
                if os.path.exists(config_cmd_file):
                    try:
                        with open(config_cmd_file, "r") as f:
                            cmd_data = json.load(f)
                        if "BURST_BASE_OFFSET" in cmd_data:
                            new_offset = float(cmd_data["BURST_BASE_OFFSET"])
                            # 1. Update running memory
                            import engine.config
                            engine.config.BURST_BASE_OFFSET = new_offset
                            print(f"\n[Supervisor] ⚙️  Config updated via LLM command! BURST_BASE_OFFSET = {new_offset}")
                            
                            # 2. Persist to config.py file
                            config_py_path = os.path.join(os.path.dirname(__file__), "engine", "config.py")
                            with open(config_py_path, "r") as f:
                                cfg_lines = f.readlines()
                            with open(config_py_path, "w") as f:
                                for line in cfg_lines:
                                    if line.startswith("BURST_BASE_OFFSET"):
                                        f.write(f"BURST_BASE_OFFSET = {new_offset}\n")
                                    else:
                                        f.write(line)
                    except Exception as e:
                        print(f"[Supervisor] Failed to process config_cmd.json: {e}")
                    finally:
                        try:
                            os.remove(config_cmd_file)
                        except:
                            pass

                # Check for RL reward feedback from the LLM
                reward_cmd_file = os.path.join(OUTPUT_DIR, "reward_cmd.json")
                if os.path.exists(reward_cmd_file):
                    try:
                        with open(reward_cmd_file, "r") as f:
                            reward_data = json.load(f)
                        impulse_name = reward_data.get("impulse_name")
                        signal = float(reward_data.get("signal", 0))
                        if impulse_name and signal != 0:
                            from engine.layer2_impulses import IMPULSE_NAMES
                            if impulse_name in IMPULSE_NAMES:
                                idx = IMPULSE_NAMES.index(impulse_name)
                                self.engine.reward(idx, signal)
                                print(f"\n[Supervisor] 🧠 RL reward: {impulse_name} {'👍' if signal > 0 else '👎'} (lr={self.engine.layer3._get_learning_rate()})")
                            else:
                                print(f"[Supervisor] ⚠️ Unknown impulse: {impulse_name}")
                    except Exception as e:
                        print(f"[Supervisor] Failed to process reward_cmd.json: {e}")
                    finally:
                        try:
                            os.remove(reward_cmd_file)
                        except:
                            pass
                
                # 执行一次完整心智跳动
                result = self.engine.tick()
                total_ticks += 1

                # 每 60 tick 检查一次状态衰减和变化
                if total_ticks % 60 == 0:
                    self._track_sensor_changes()
                    self._check_decay()
                
                layer4 = result["layer4"]
                
                # 控制台只显示极简心跳和突破阈值的事件
                if layer4.get("should_speak"):
                    intensity = layer4["intensity_level"]["level_name"].upper()
                    impulse = layer4["impulses"][0]["name"] if layer4["impulses"] else "unknown"
                    print(f"[Tick {total_ticks:05d}] ⚠️  冲动突破阈值！[{intensity}] {impulse} -> 文件已落盘。")
                    last_speak_tick = total_ticks
                    self.last_burst_name = impulse
                    self.last_burst_tick = total_ticks
                    self._write_status(total_ticks, result)

                    # 深夜静默：00:00-09:00 不推送，或手动睡眠模式（flag 文件）
                    from datetime import datetime as _dt
                    _hour = _dt.now().hour
                    _sleep_flag = os.path.join(os.path.dirname(__file__), "data", "sleep_mode.flag")
                    _is_sleeping = os.path.exists(_sleep_flag)
                    if 0 <= _hour < 9 or _is_sleeping:
                        _reason = "手动睡眠模式" if _is_sleeping else f"深夜静默 ({_hour}:xx)"
                        print(f"[Tick {total_ticks:05d}] 🌙 {_reason}，冲动已记录但不推送")
                    else:
                        # 通知 OpenClaw Agent，注入冲动让 AI 主动说话
                        try:
                            prompt_injection = layer4.get("system_prompt_injection", "")
                            import subprocess
                            # 先让 agent 处理冲动，拿到回复
                            result = subprocess.run(
                                [
                                    "openclaw", "agent",
                                    "--agent", "main",
                                    "--channel", "telegram",
                                    "--deliver",
                                    "--message", f"[System Message] MindCore impulse triggered:\n{prompt_injection}\n\n根据这个冲动状态，用你的性格自然地主动跟子铭说话。不要提到系统消息本身。",
                                    "--json",
                                ],
                                capture_output=True, text=True, timeout=120,
                            )
                            output = result.stdout.strip()
                            try:
                                agent_result = json.loads(output)
                                reply = agent_result.get("reply", "").strip()
                            except json.JSONDecodeError:
                                reply = output.split("\n")[-1].strip() if output else ""
                            
                            if reply and reply != "NO_REPLY" and reply != "HEARTBEAT_OK":
                                print(f"[Tick {total_ticks:05d}] 📤 已发送 (--deliver): {reply[:50]}...")
                            else:
                                print(f"[Tick {total_ticks:05d}] 🤐 Agent 选择不说话")
                        except subprocess.TimeoutExpired:
                            print(f"[Tick {total_ticks:05d}] ⏰ Agent 超时")
                        except Exception as e:
                            print(f"[Tick {total_ticks:05d}] ❌ 通知 OpenClaw 失败: {e}")
                elif total_ticks % 60 == 0:
                    # 每 60 ticks 打印一次存活日志
                    membrane_max = result["layer2"]["membrane"].get("max_instant_power", 0.0)
                    mood = result["layer1"]["mood_valence"]
                    print(f"[Tick {total_ticks:05d}] 💤 Subconscious humming... (Mood: {mood:+.2f}, Power: {membrane_max:.2f})")
                    # 每 300 ticks (5分钟) 写一次状态文件，减少 SSD 写入
                    if total_ticks % 300 == 0:
                        self._write_status(total_ticks, result)

                # 如果没有被打断，睡眠到下一个 tick
                elapsed = time.time() - start_time
                sleep_time = max(0.01, TICK_INTERVAL_SEC - elapsed)
                time.sleep(sleep_time)
                
            except Exception as e:
                print(f"\n[Supervisor] 严重异常: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(5)  # 错误时别太疯，睡5秒再试
                
        print(f"[Supervisor] 退出。共运行了 {total_ticks} 周期。")
        sys.exit(0)

if __name__ == "__main__":
    supervisor = Supervisor()
    supervisor.run()
