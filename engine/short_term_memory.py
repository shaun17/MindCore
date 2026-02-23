"""
short_term_memory.py — 短期工作记忆管理 (Short-Term Working Memory)
仿生情感心智引擎 (Biomimetic Mind Engine)

5-slot FIFO 缓冲区，模拟人脑工作记忆。
每条记忆带时间戳和衰减权重，越久越淡。

写入方式：原子写入（tmp + rename），防止引擎读到半写 JSON。
"""

import json
import os
import time
import tempfile
from engine.config import SHORT_TERM_MEMORY_PATH

MAX_SLOTS = 5
HALFLIFE_SECONDS = 7200  # 2 小时半衰期


def _load_stm() -> dict:
    """安全读取 ShortTermMemory.json"""
    try:
        with open(SHORT_TERM_MEMORY_PATH, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {
            "mood_valence": 0.0,
            "unresolved_events": [],
            "conversation_buffer": [],
        }


def _save_stm(data: dict):
    """原子写入：先写临时文件，再 rename"""
    dir_path = os.path.dirname(SHORT_TERM_MEMORY_PATH)
    fd, tmp_path = tempfile.mkstemp(dir=dir_path, suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, SHORT_TERM_MEMORY_PATH)
    except Exception:
        # 清理临时文件
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def push_memory(topic: str, keywords: list, emotion: str = "neutral"):
    """
    写入一条对话记忆到缓冲区。

    Args:
        topic: 对话主题摘要（如 "聊攀岩计划"）
        keywords: 关键词列表（如 ["攀岩", "运动", "周末"]）
        emotion: 对话情绪标签（如 "excited", "neutral", "sad"）
    """
    data = _load_stm()
    buf = data.get("conversation_buffer", [])

    entry = {
        "topic": topic,
        "keywords": keywords,
        "emotion": emotion,
        "timestamp": time.time(),
    }

    buf.append(entry)

    # FIFO：超过 5 条就丢最旧的
    if len(buf) > MAX_SLOTS:
        buf = buf[-MAX_SLOTS:]

    data["conversation_buffer"] = buf
    _save_stm(data)
    return entry


def get_memories_weighted() -> list:
    """
    读取缓冲区并计算衰减权重。

    Returns:
        list of dict: 每条记忆附带 weight (0.0~1.0)
    """
    data = _load_stm()
    buf = data.get("conversation_buffer", [])
    now = time.time()
    result = []

    for entry in buf:
        age = now - entry.get("timestamp", now)
        # 指数衰减：weight = 0.5 ^ (age / halflife)
        weight = 0.5 ** (age / HALFLIFE_SECONDS)
        result.append({
            **entry,
            "weight": round(weight, 4),
        })

    return result


def clear_buffer():
    """清空对话缓冲区（保留 mood 和 events）"""
    data = _load_stm()
    data["conversation_buffer"] = []
    _save_stm(data)
