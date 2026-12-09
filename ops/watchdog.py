"""Watchdog (AUTONOMY_PLAN.md phase 5, owner's feature 4). Runs every 2 minutes as ubuntu (systemd timer), outside
the bot, so it still works when the bot hangs. It
  - restarts coinbot when the service is down / failed, or its main loop stopped writing heartbeat.txt (15 min);
    at most 3 restarts an hour, then it only alerts
  - alerts (each kind at most every 6 h): low disk / memory, a failed AI job, AI market data older than 3 h,
    server clock off Binance by 1 s+
It never touches orders or positions (the bot's own checks do that). Skips while ops/deploy.sh holds its lock.
Usage: python3 ops/watchdog.py [--dry]   (state: watchdog_state.json next to the bot)"""
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(HERE, "watchdog_state.json")
HEARTBEAT = os.path.join(HERE, "heartbeat.txt")
REGIME = os.environ.get("AI_REGIME", "/srv/coinai/outbox/regime.json")
STALL_S, RESTARTS_PER_HOUR, ALERT_EVERY_S = 15 * 60, 3, 6 * 3600
MIN_DISK_GB, MIN_MEM_MB, MAX_DRIFT_MS, AI_STALE_S = 2.0, 150, 1000, 3 * 3600
AI_UNITS = ("coinai-hourly.service", "coinai-daily.service", "coinai-snapshot.service", "coinai-signals.service",
            "coinai-dev.service")


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60)


def mem_free_mb():
    info = dict(line.split(":", 1) for line in open("/proc/meminfo"))
    kb = lambda k: int(info[k].split()[0])
    return (kb("MemAvailable") + kb("SwapFree")) / 1024


def clock_drift_ms():
    t0 = time.time() * 1000
    server = json.load(urllib.request.urlopen("https://fapi.binance.com/fapi/v1/time", timeout=10))["serverTime"]
    return server - (t0 + time.time() * 1000) / 2


def checks(now, state, probe):
    """-> (restart reason or '', [(alert kind, text)]). probe: dict of the measurements (injected in tests)."""
    restart = ""
    if probe["service"] not in ("active", "activating", "reloading"):
        restart = f"봇 서비스가 '{probe['service']}' 상태"
    elif probe["heartbeat_age"] is not None and probe["heartbeat_age"] > STALL_S and probe["uptime"] > STALL_S:
        restart = f"매매 루프가 {probe['heartbeat_age'] / 60:.0f}분째 멈춤"
    alerts = []
    if probe["disk_gb"] < MIN_DISK_GB:
        alerts.append(("disk", f"디스크 여유 {probe['disk_gb']:.1f}GB"))
    if probe["mem_mb"] < MIN_MEM_MB:
        alerts.append(("mem", f"메모리+스왑 여유 {probe['mem_mb']:.0f}MB"))
    for unit in probe["failed_units"]:
        alerts.append((unit, f"AI 작업 실패: {unit}"))
    if probe["ai_age"] is not None and probe["ai_age"] > AI_STALE_S:
        alerts.append(("ai_stale", f"AI 시장 데이터가 {probe['ai_age'] / 3600:.0f}시간째 갱신 안 됨"))
    if probe["drift_ms"] is not None and abs(probe["drift_ms"]) > MAX_DRIFT_MS:
        alerts.append(("clock", f"서버 시계가 바이낸스와 {probe['drift_ms'] / 1000:+.1f}초 차이"))
    due = [(k, t) for k, t in alerts if now - state.get("alerted", {}).get(k, 0) > ALERT_EVERY_S]
    return restart, due


def measure(now):
    age = lambda p: now - os.path.getmtime(p) if os.path.exists(p) else None
    started = sh("systemctl", "show", "coinbot", "-p", "ActiveEnterTimestampMonotonic", "--value").stdout.strip()
    try:
        drift = clock_drift_ms()
    except Exception:
        drift = None
    return {"service": sh("systemctl", "is-active", "coinbot").stdout.strip(),
            "heartbeat_age": age(HEARTBEAT),
            "uptime": time.monotonic() - int(started or 0) / 1e6,
            "disk_gb": shutil.disk_usage(HERE).free / 1e9, "mem_mb": mem_free_mb(),
            "failed_units": [u for u in AI_UNITS if sh("systemctl", "is-failed", u).stdout.strip() == "failed"],
            "ai_age": age(REGIME) if os.path.exists(os.path.dirname(REGIME)) else None, "drift_ms": drift}


def notify(text):
    sys.path.insert(0, HERE)
    import bot  # loads .env; only imported when there is something to say
    bot.notify(text)


def main(dry=False):
    import fcntl  # Linux only (the tests import this module on Windows)
    lock = open("/tmp/coinbot-deploy.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return "deploy running: skipped"
    now = time.time()
    try:
        state = json.load(open(STATE))
    except (OSError, ValueError):
        state = {}
    probe = measure(now)
    restart, alerts = checks(now, state, probe)
    msgs = [f"⚠️ 서버 점검: {t}" for _, t in alerts]
    for k, _ in alerts:
        state.setdefault("alerted", {})[k] = now
    if restart:
        recent = [t for t in state.get("restarts", []) if now - t < 3600]
        if len(recent) < RESTARTS_PER_HOUR:
            if not dry:
                sh("sudo", "systemctl", "reset-failed", "coinbot")
                sh("sudo", "systemctl", "restart", "coinbot")
            state["restarts"] = recent + [now]
            msgs.append(f"🔁 봇 자동 재시작: {restart}")
        elif now - state.get("alerted", {}).get("restart_limit", 0) > 3600:
            state.setdefault("alerted", {})["restart_limit"] = now
            msgs.append(f"🚨 봇이 계속 멈춰요 ({restart}). 1시간에 {RESTARTS_PER_HOUR}번 재시작해도 안 돼서 멈췄어요. 직접 확인이 필요해요.")
    if msgs and not dry:
        notify("\n".join(msgs))
    json.dump(state, open(STATE, "w"))
    return "\n".join(msgs) or "ok"


if __name__ == "__main__":
    print(main(dry="--dry" in sys.argv), json.dumps(measure(time.time()) if "--dry" in sys.argv else {}, ensure_ascii=False))
