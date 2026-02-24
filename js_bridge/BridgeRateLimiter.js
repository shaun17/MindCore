/**
 * BridgeRateLimiter.js — 5 层 Bridge 频率控制
 *
 * 防止 burst flooding 导致写锁争用卡死（曾出现 274次/小时）。
 *
 * 5 层防护：
 *   1) 滑动窗口硬上限：60 分钟内最多投递 10 次
 *   2) 最小间隔：两次投递至少间隔 120 秒
 *   3) 队列缓冲：被拦截的脉冲入队（上限 3），满时丢弃最旧
 *   4) 计数器持久化：时间戳写入文件，崩溃重启后不归零
 *   5) 锁感知：检测 main session 锁状态（TODO: 待接入）
 */

const fs = require('fs');
const path = require('path');

const BRIDGE_MAX_PER_HOUR = 10;
const BRIDGE_MIN_INTERVAL_SEC = 120;
const BRIDGE_QUEUE_MAX = 3;
const BRIDGE_STATE_FILE = 'bridge_rate_state.json';

class BridgeRateLimiter {
    constructor(dataDir) {
        this.dataDir = dataDir || path.resolve(__dirname, '../data');
        this.stateFilePath = path.join(this.dataDir, BRIDGE_STATE_FILE);
        this.deliveryTimestamps = [];
        this.queue = [];
        this._drainTimer = null;
        this._loadState();
    }

    attempt(message, deliverFn) {
        const now = Date.now();

        // --- 层 5: 锁感知 ---
        // TODO: 接入 main session 锁状态检测
        // if (this._isMainSessionLocked()) {
        //     this._enqueue(message);
        //     return { allowed: false, reason: 'main_session_locked' };
        // }

        // --- 层 1: 滑动窗口硬上限 ---
        this._pruneOldTimestamps(now);
        if (this.deliveryTimestamps.length >= BRIDGE_MAX_PER_HOUR) {
            console.log(`[RateLimiter] ⛔ 滑动窗口已满 (${this.deliveryTimestamps.length}/${BRIDGE_MAX_PER_HOUR}/h)，入队`);
            this._enqueue(message);
            return { allowed: false, reason: 'window_full' };
        }

        // --- 层 2: 最小间隔 ---
        const last = this.deliveryTimestamps[this.deliveryTimestamps.length - 1] || 0;
        const elapsed = (now - last) / 1000;
        if (elapsed < BRIDGE_MIN_INTERVAL_SEC) {
            console.log(`[RateLimiter] ⏳ 间隔不足 (${elapsed.toFixed(0)}s < ${BRIDGE_MIN_INTERVAL_SEC}s)，入队`);
            this._enqueue(message);
            return { allowed: false, reason: 'interval_too_short' };
        }

        // --- 通过所有检查，投递 ---
        this._recordDelivery(now);
        deliverFn(message);
        this._scheduleDrain(deliverFn);
        return { allowed: true };
    }

    getStatus() {
        const now = Date.now();
        this._pruneOldTimestamps(now);
        const last = this.deliveryTimestamps[this.deliveryTimestamps.length - 1] || 0;
        return {
            deliveriesInWindow: this.deliveryTimestamps.length,
            maxPerHour: BRIDGE_MAX_PER_HOUR,
            secondsSinceLast: last ? ((now - last) / 1000).toFixed(0) : 'never',
            minIntervalSec: BRIDGE_MIN_INTERVAL_SEC,
            queueLength: this.queue.length,
            queueMax: BRIDGE_QUEUE_MAX,
        };
    }

    shutdown() {
        if (this._drainTimer) {
            clearTimeout(this._drainTimer);
            this._drainTimer = null;
        }
        this._saveState();
    }

    _enqueue(message) {
        this.queue.push({ message, enqueuedAt: Date.now() });
        while (this.queue.length > BRIDGE_QUEUE_MAX) {
            const dropped = this.queue.shift();
            console.log(`[RateLimiter] 🗑️  队列已满，丢弃最旧脉冲 (入队于 ${new Date(dropped.enqueuedAt).toISOString()})`);
        }
    }

    _scheduleDrain(deliverFn) {
        if (this._drainTimer) return;
        if (this.queue.length === 0) return;

        const now = Date.now();
        const last = this.deliveryTimestamps[this.deliveryTimestamps.length - 1] || 0;
        const waitMs = Math.max(0, BRIDGE_MIN_INTERVAL_SEC * 1000 - (now - last)) + 500;

        this._drainTimer = setTimeout(() => {
            this._drainTimer = null;
            if (this.queue.length === 0) return;

            const drainNow = Date.now();
            this._pruneOldTimestamps(drainNow);

            const lastTs = this.deliveryTimestamps[this.deliveryTimestamps.length - 1] || 0;
            const elapsedSec = (drainNow - lastTs) / 1000;

            if (this.deliveryTimestamps.length < BRIDGE_MAX_PER_HOUR && elapsedSec >= BRIDGE_MIN_INTERVAL_SEC) {
                const item = this.queue.shift();
                console.log(`[RateLimiter] 📤 从队列排出一条脉冲 (队列剩余 ${this.queue.length})`);
                this._recordDelivery(drainNow);
                deliverFn(item.message);
            }

            if (this.queue.length > 0) {
                this._scheduleDrain(deliverFn);
            }
        }, waitMs);
    }

    _pruneOldTimestamps(now) {
        const cutoff = now - 60 * 60 * 1000;
        this.deliveryTimestamps = this.deliveryTimestamps.filter(ts => ts > cutoff);
    }

    _recordDelivery(now) {
        this.deliveryTimestamps.push(now);
        this._saveState();
    }

    _saveState() {
        try {
            if (!fs.existsSync(this.dataDir)) {
                fs.mkdirSync(this.dataDir, { recursive: true });
            }
            const state = { deliveryTimestamps: this.deliveryTimestamps };
            const tmpPath = this.stateFilePath + '.tmp';
            fs.writeFileSync(tmpPath, JSON.stringify(state, null, 2), 'utf8');
            fs.renameSync(tmpPath, this.stateFilePath);
        } catch (e) {
            console.error('[RateLimiter] ❌ 持久化失败:', e.message);
        }
    }

    _loadState() {
        try {
            if (fs.existsSync(this.stateFilePath)) {
                const raw = fs.readFileSync(this.stateFilePath, 'utf8');
                const state = JSON.parse(raw);
                if (Array.isArray(state.deliveryTimestamps)) {
                    this.deliveryTimestamps = state.deliveryTimestamps;
                    this._pruneOldTimestamps(Date.now());
                    console.log(`[RateLimiter] 📂 已恢复 ${this.deliveryTimestamps.length} 条投递记录`);
                }
            }
        } catch (e) {
            console.warn('[RateLimiter] ⚠️ 读取持久化状态失败，从零开始:', e.message);
            this.deliveryTimestamps = [];
        }
    }
}

module.exports = BridgeRateLimiter;
