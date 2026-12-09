"""Bot side of the AI system's changes (AUTONOMY_PLAN.md phase 3). The AI user can only drop request files in its
outbox; this module, inside the bot, decides. It accepts nothing but:
  - exit parameters of ALLOWED engines, within +-25% of the value before the AI first touched it and inside LIMITS,
    only for settings that are already on (it never switches a stop / trailing / take-profit on or off)
  - block lists of market states per side (blocks live entries only: it can only make the bot trade less)
Never modes, leverage, size or loss limits. One parameter change per engine per 7 days, one block change per day,
every change reported to Telegram and undoable ('자동조정 되돌려 <engine>'), '자동조정 off' stops it."""
import json
import os
import time

import engines
import strategy

HERE = os.path.dirname(os.path.abspath(__file__))
OUTBOX = os.environ.get("AI_OUTBOX", "/srv/coinai/outbox")
APPLIED = os.path.join(HERE, "ai_applied.jsonl")  # every decision; the AI reads it from its state copy
OFF_FILE = os.path.join(HERE, "ai_apply_off.txt")
ATR_ENGINES = tuple(n for n in engines.NEW if n.startswith(("combo_", "tv_")))
EXIT_KEYS = {"pullback": ("tp_atr", "hold_hours"), **{n: ("stop_atr", "tp_r", "trail_atr", "hold_hours") for n in ATR_ENGINES}}
BLOCKABLE = ("pullback", "short_engine", "cloud", "supertrend_3m_bounce") + ATR_ENGINES
LIMITS = {"tp_atr": (1.5, 6), "stop_atr": (0.75, 4), "tp_r": (0.75, 5), "trail_atr": (0.75, 4), "hold_hours": (6, 48)}
STEP = 0.25
LABELS = ("강한 상승", "약한 상승", "횡보", "약한 하락", "강한 하락", "급격한 추세 전환", "고변동성", "저변동성")
PULLBACK_DEFAULTS = {"tp_atr": strategy.TP_ATR, "hold_hours": 24}
WEEK, DAY = 7 * 86400, 86400


def value(engine, cfg, key):
    """The setting in force (pullback's keys are absent until changed: its coded defaults)."""
    v = cfg.get(key)
    return PULLBACK_DEFAULTS.get(key) if v is None and engine == "pullback" else v


def history(path=None):
    path = path or APPLIED
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def baseline(engine, cfg, log):
    """The values before the AI's first change: the +-25% band never drifts."""
    base = {}
    for r in log:
        if r["engine"] == engine and r["status"] == "applied":
            for k, v in r["before"].items():
                base.setdefault(k, v)
    return {**{k: value(engine, cfg, k) for k in EXIT_KEYS.get(engine, ())}, **base}


def validate(engine, new, cfg, base):
    """'' when every key of the requested change is allowed, else why not."""
    if engine not in BLOCKABLE or not new:
        return f"{engine}: 바꿀 수 없는 전략"
    for k, v in new.items():
        if k == "block_regimes":
            if not (isinstance(v, dict) and set(v) <= {"LONG", "SHORT"}
                    and all(isinstance(x, list) and set(x) <= set(LABELS) for x in v.values())):
                return "block_regimes 형식 오류"
            continue
        if k not in EXIT_KEYS.get(engine, ()):
            return f"{k}: 바꿀 수 없는 항목"
        b = base.get(k)
        if value(engine, cfg, k) is None or b is None:
            return f"{k}: 지금 꺼져 있는 설정은 켜지 않음"
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not LIMITS[k][0] <= v <= LIMITS[k][1] \
                or abs(v / b - 1) > STEP + 1e-9:
            return f"{k} {v}: 허용 범위 밖 (원래 {b}의 ±25%, {LIMITS[k][0]}~{LIMITS[k][1]})"
    return ""


def _record(row):
    with open(APPLIED, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _set(engine, values):
    cfg = engines.config(engine)
    for k, v in values.items():
        if v is None:
            cfg.pop(k, None)
        else:
            cfg[k] = v
    engines.save(engine, cfg)


def _show(values):
    return ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in values.items())


def revert(applied_id, by, now=None):
    """Put back the values of one applied change -> message. Refused if the settings changed since (owner's edit)."""
    log = history()
    r = next((x for x in log if x["id"] == applied_id and x["status"] == "applied"), None)
    if not r or any(x["status"] == "reverted" and x.get("of") == applied_id for x in log):
        return "되돌릴 변경이 없어요."
    cfg = engines.config(r["engine"])
    if any(cfg.get(k) != v for k, v in r["after"].items()):
        return f"{r['engine']}: 그 뒤에 설정이 바뀌어서 자동으로 되돌리지 않았어요."
    _set(r["engine"], r["before_raw"])
    _record({"id": f"revert-{applied_id}", "time": now or time.time(), "engine": r["engine"], "status": "reverted",
             "of": applied_id, "before": r["after"], "after": r["before"], "reason": by})
    return f"↩️ {r['engine']} 되돌림: {_show(r['before'])} ({by})"


def handle(req, now):
    """One request dict -> Telegram text (every outcome is recorded)."""
    rid, engine = str(req.get("id", "")), req.get("engine", "")
    if req.get("revert"):
        msg = revert(str(req["revert"]), req.get("reason", "AI: 바꾼 뒤 성적이 나빠짐"), now)
        _record({"id": rid, "time": now, "engine": engine, "status": "done", "of": req["revert"], "reason": msg})
        return msg
    new, log = req.get("set") or {}, history()
    if engine not in BLOCKABLE:
        why = f"{engine}: 바꿀 수 없는 전략"
    else:
        cfg = engines.config(engine)
        why = validate(engine, new, cfg, baseline(engine, cfg, log))
        params = any(k != "block_regimes" for k in new)
        gap = WEEK if params else DAY
        if not why and any(x["engine"] == engine and x["status"] == "applied" and now - x["time"] < gap
                           and any(k != "block_regimes" for k in x["after"]) == params for x in log):
            why = "너무 자주 바꾸려 함 (설정은 7일, 시장 상황 제한은 하루에 한 번)"
    if why:
        _record({"id": rid, "time": now, "engine": engine, "status": "rejected", "reason": why, "after": new})
        return f"🚫 AI 변경 거절 ({engine}): {why}"
    before = {k: cfg.get(k) if k == "block_regimes" else value(engine, cfg, k) for k in new}
    raw = {k: cfg.get(k) for k in new}
    _set(engine, new)
    _record({"id": rid, "time": now, "engine": engine, "status": "applied", "before": before, "before_raw": raw,
             "after": new, "reason": req.get("reason", "")})
    return (f"🔧 AI가 {engine} 설정을 바꿨어요\n{_show(before)}\n→ {_show(new)}\n이유: {req.get('reason', '')}\n"
            f"되돌리기: '자동조정 되돌려 {engine}'")


def process(notify, now=None):
    """Apply every new request-*.json in the AI outbox once. Off switch: requests wait."""
    if not os.path.isdir(OUTBOX) or os.path.exists(OFF_FILE):
        return
    seen = {r["id"] for r in history()}
    for name in sorted(os.listdir(OUTBOX)):
        if not (name.startswith("request-") and name.endswith(".json")):
            continue
        try:
            req = json.load(open(os.path.join(OUTBOX, name), encoding="utf-8"))
            if str(req.get("id", "")) and str(req["id"]) not in seen:
                notify(handle(req, now or time.time()))
                seen.add(str(req["id"]))
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass  # a broken request file is ignored, never fatal to the bot


def regime_blocked(engine, side, now=None):
    """Why a live entry is blocked by the market state, or ''. Fails open: no / old (3h+) regime file, no list."""
    try:
        blocks = engines.config(engine).get("block_regimes", {}).get(side, [])
        if not blocks:
            return ""
        r = json.load(open(os.path.join(OUTBOX, "regime.json"), encoding="utf-8"))
        if (now or time.time()) * 1000 - r["hour_ms"] > 3 * 3_600_000:
            return ""
        hit = [x for x in (r["label"], r["vol"]) if x in blocks]
        return f"시장 상황 '{hit[0]}'에서는 진입 안 함" if hit else ""
    except (OSError, ValueError, KeyError, AttributeError):
        return ""


def command(words):
    """Telegram '자동조정 [off|on|되돌려 <engine>]'."""
    arg = words[1].lower() if len(words) > 1 else ""
    if arg in ("off", "끄기", "꺼"):
        open(OFF_FILE, "w").write(str(int(time.time())))
        return "⏸ AI 자동 조정을 껐어요. 켜려면 '자동조정 on'."
    if arg in ("on", "켜기", "켜"):
        if os.path.exists(OFF_FILE):
            os.remove(OFF_FILE)
        return "▶️ AI 자동 조정을 켰어요."
    log = history()
    if arg in ("되돌려", "revert") and len(words) > 2:
        done = {r.get("of") for r in log if r["status"] == "reverted"}
        mine = [r for r in log if r["engine"] == words[2].lower() and r["status"] == "applied" and r["id"] not in done]
        return revert(mine[-1]["id"], "주인 요청") if mine else "되돌릴 변경이 없어요."
    lines = [f"🔧 AI 자동 조정: {'꺼짐' if os.path.exists(OFF_FILE) else '켜짐'}"]
    for r in log[-6:]:
        if r["status"] in ("applied", "reverted", "rejected"):
            lines.append(f"• {time.strftime('%m-%d %H:%M', time.gmtime(r['time'] + 9 * 3600))} {r['engine']} "
                         f"{ {'applied': '적용', 'reverted': '되돌림', 'rejected': '거절'}[r['status']]}: "
                         f"{_show(r['after']) if r.get('after') else r.get('reason', '')}")
    if len(lines) == 1:
        lines.append("아직 바꾼 설정이 없어요.")
    return "\n".join(lines + ["끄기 '자동조정 off' · 되돌리기 '자동조정 되돌려 <전략>'"])
