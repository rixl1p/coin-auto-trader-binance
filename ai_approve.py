"""Bot side of the AI strategy competition (AUTONOMY_PLAN.md phase 4). Inside the bot (it has the Telegram token):
  - asks the owner about each new approve-<id>.json the AI system wrote (once)
  - '승인 <id>': takes the file from the AI repo at the commit named in the request, checks it is the same file
    (sha256) and passes ai_guard, copies it to /srv/coinai/approved (the AI user cannot write there) and records it in
    ai_engines.json -> a PAPER engine ai_<id>. '거절 <id>' records the refusal
  - sync() (main loop only) registers those engines; signal() turns the runner's signals.json into engine signals.
AI-written code never runs in the bot process. Live trading would still need '엔진 ai_<id> live 확인'."""
import hashlib
import json
import os
import subprocess
import time

import ai_guard
import engines

HERE = os.path.dirname(os.path.abspath(__file__))
OUTBOX = os.environ.get("AI_OUTBOX", "/srv/coinai/outbox")
APPROVED = os.environ.get("AI_APPROVED", "/srv/coinai/approved")
REPO = os.environ.get("AI_REPO", "/srv/coinai/repo.git")
REGISTRY = os.path.join(HERE, "ai_engines.json")
DECISIONS = os.path.join(HERE, "ai_decisions.json")
FRESH_MS = 40 * 60_000  # a signal's candle opened at most this long ago (closed 25 minutes ago at most)
_SIG = {"mtime": 0, "data": {}}


def _load(path, default):
    try:
        return json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _save(path, data):
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)


def _request(sid):
    req = _load(os.path.join(OUTBOX, f"approve-{sid}.json"), None)
    return req if isinstance(req, dict) and req.get("id") == sid else None


def pending(notify):
    """Telegram every approve request not asked yet."""
    if not os.path.isdir(OUTBOX):
        return
    done = _load(DECISIONS, {})
    for name in sorted(os.listdir(OUTBOX)):
        if not (name.startswith("approve-") and name.endswith(".json")):
            continue
        sid = name[8:-5]
        req = _request(sid)
        if not req or sid in done:
            continue
        done[sid] = {"status": "asked", "time": time.time()}
        _save(DECISIONS, done)
        notify(f"🧪 AI 전략 후보 ai_{sid} (레인 {req.get('lane')})\n{str(req.get('summary', ''))[:2500]}\n"
               f"검토 AI: {'; '.join(map(str, req.get('review', [])))[:400]}\n"
               f"모의매매로 추가하려면 '승인 {sid}', 버리려면 '거절 {sid}' (실거래는 따로 '엔진 ai_{sid} live 확인')")


def decide(sid, yes, now=None):
    """'승인' / '거절' -> Telegram text."""
    sid = sid.lower().removeprefix("ai_")
    done = _load(DECISIONS, {})
    req = _request(sid)
    if not req or sid not in done:
        return f"ai_{sid} 요청이 없어요."
    if done[sid]["status"] != "asked":
        return f"ai_{sid}는 이미 처리했어요 ({done[sid]['status']})."
    if not yes:
        done[sid] = {"status": "rejected", "time": now or time.time()}
        _save(DECISIONS, done)
        return f"🗑 ai_{sid} 거절했어요."
    try:
        src = subprocess.run(["git", "--git-dir", REPO, "show", f"{req['commit']}:{req['path']}"], capture_output=True,
                             text=True, timeout=30, check=True).stdout
    except (subprocess.SubprocessError, OSError, KeyError) as e:
        return f"⚠️ ai_{sid} 파일을 저장소에서 못 읽었어요: {str(e)[:120]}"
    if hashlib.sha256(src.encode("utf-8")).hexdigest() != req.get("sha256"):
        return f"⚠️ ai_{sid} 파일이 요청 내용과 달라서 승인하지 않았어요."
    why = ai_guard.check(src)
    if why:
        return f"⚠️ ai_{sid} 코드 검사 탈락: {why}"
    meta = ai_guard.meta(src)
    os.makedirs(APPROVED, exist_ok=True)
    with open(os.path.join(APPROVED, f"{sid}.py"), "w", encoding="utf-8", newline="\n") as fh:  # same bytes, same sha256
        fh.write(src)
    reg = _load(REGISTRY, {})
    reg[sid] = {"name": meta["NAME"], "lane": meta["LANE"], "side": meta["SIDE"], "exit": meta["EXIT"],
                "sha256": req["sha256"], "commit": req["commit"], "approved": now or time.time()}
    _save(REGISTRY, reg)
    done[sid] = {"status": "approved", "time": now or time.time()}
    _save(DECISIONS, done)
    return (f"✅ ai_{sid} 모의매매 엔진으로 추가했어요 ({meta['NAME']}). 신호는 15분마다 들어오고 성적은 '엔진'에서 봐요.\n"
            f"실거래는 성적을 보고 '엔진 ai_{sid} live 확인'으로만 켜져요.")


def sync():
    """Register every approved strategy as an engine (call from the main loop: engines.NEW is iterated there)."""
    added = []
    for sid, info in _load(REGISTRY, {}).items():
        name = f"ai_{sid}"
        if name in engines.NEW:
            continue
        engines.register(name, {"mode": "paper", "timeframe": "15m", "atr_period": 14, "multiplier": 0, **info["exit"],
                                "max_stop_pct": 100.0, "max_notional_usdt": 50, "cost_pct": 0.14, "max_paper_open": 30,
                                "exit_on_flip": False})
        engines.MODES[name] = ("paper", "off", "live")
        engines.NEW[name] = f"AI-{sid.upper()} {info['name']}"[:60]
        added.append(name)
    return added


def signal(name, symbol, now_ms):
    """The runner's signal for this engine and coin on a candle that just closed, as an engine signal, or None."""
    path = os.path.join(OUTBOX, "signals.json")
    try:
        m = os.path.getmtime(path)
        if m != _SIG["mtime"]:
            _SIG["data"], _SIG["mtime"] = json.load(open(path, encoding="utf-8")), m
    except (OSError, ValueError):
        return None
    e = _SIG["data"].get("engines", {}).get(name[3:], {}).get(symbol)
    if not e or now_ms - e[1] > FRESH_MS or e[0] not in ("LONG", "SHORT") or not e[3] or e[3] != e[3]:
        return None
    return {"side": e[0], "signal_t": e[1], "close": e[2], "atr": e[3], "trend": str(e[1]), "entry_type": "AI",
            "reason": engines.NEW.get(name, name)}
