"""Backtest + Strategy agents (AUTONOMY_PLAN.md phase 3), run daily on the server as coinai.
Exit tuning: each engine's recorded entries (they stay fixed) are replayed on 5m candles with other exit values.
  1. search   multipliers 0.75..1.25 of today's values; the best on the OLDER half must also beat today's values on
              the NEWER half: paired mean > 0 and trade-level sign-flip p <= 0.05, 30+ entries per half, 5+ days in
              all -> ask the bot to apply at once (owner 2026-12-02: "apply after 5 days", was 10 days + 5 of paper)
  2. watch    after the bot applied it, the old values doing better on 30+ new entries (p <= 0.1) -> ask to revert
Market states (owner's feature 2): an engine + side losing in a state, clearly worse there than elsewhere (label
shuffles p <= 0.05, 30+ trades on 5+ days in the last 60 days) -> ask the bot to block live entries in that state.
The AI only asks (request-*.json in its outbox); ai_apply.py inside the bot checks the bounds and applies."""
import itertools
import json
import os
import random
import time
from collections import defaultdict

import ai_analyst
import ai_apply
import ai_db
import combo_engine as ce
import strategy

DAY_MS, BAR = 86_400_000, 300_000
COST = 0.14
MAX_BARS = 360  # 30 h of 5m candles: the longest hold the bounds allow for a 24 h engine
MIN_N, MIN_DAYS = 30, 5
WINDOW_DAYS = 90  # older records are from another market
MULTS = (0.75, 0.875, 1.0, 1.125, 1.25)
RETRY_DAYS = 30  # a candidate that failed is not proposed again for this long
PULLBACK_ROWS = "눌림 돌파 / 익절 ATR 3배"  # learn_mom records of every signal meeting the live pullback rules
KEEP_AFTER_DAYS = 30
FETCH_PER_RUN, FETCH_SLEEP = 500, 0.4  # shares the server's IP weight with the bot: slow on purpose


def simulate(bars, side, px, stop_d, take_d, trail_d, hold_bars):
    """Net % of one entry on bars [o, h, l, c], like paper.PaperBook: stop first (gap fills at the open), trailing
    from the best price of earlier bars, take-profit, else the close when the hold limit ends."""
    s = 1 if side == "LONG" else -1
    stop, take = px - s * stop_d, None if take_d is None else px + s * take_d
    best, last = px, px
    for o, h, l, c in bars[:hold_bars]:
        line = stop if trail_d is None else (max if s > 0 else min)(stop, best - s * trail_d)
        bad, good = (l, h) if s > 0 else (h, l)
        if s * (bad - line) <= 0:
            return s * ((line if s * (o - line) > 0 else o) / px - 1) * 100 - COST
        if take is not None and s * (good - take) >= 0:
            return s * (take / px - 1) * 100 - COST
        if s * (good - best) > 0:
            best = good
        last = c
    return s * (last / px - 1) * 100 - COST


def outcome(engine, p, e):
    """Net % of entry e with exit values p."""
    if engine == "pullback":  # chart stop as recorded; take-profit tp_atr x 15m ATR
        stop_d = e["sl"] / 100 * e["px"]
        take_d = p["tp_atr"] * e["atr"]
        trail_d = None
    else:
        stop_d = p["stop_atr"] * e["atr"]
        take_d = p["tp_r"] * stop_d if p.get("tp_r") else None
        trail_d = p["trail_atr"] * e["atr"] if p.get("trail_atr") else None
    return simulate(e["bars"], e["side"], e["px"], stop_d, take_d, trail_d, int(p["hold_hours"] * 12))


def diffs(engine, new, old, entries):
    """Paired new - old results per entry -> (mean, {entry: diff}).
    shortcut: entries of one day move together, so a trade-level test is looser than the day-level one used up to
    2026-12-01 (which needed 5+ days per half); the +-25% bounds and the automatic revert carry that risk."""
    each = {i: outcome(engine, new, e) - outcome(engine, old, e) for i, e in enumerate(entries)}
    return (sum(each.values()) / len(entries) if entries else 0.0), each


def day_p(by_day, iters=4000, seed=1):
    """One-sided sign-flip test on the day sums: how often random signs reach the real total."""
    xs = list(by_day.values())
    real = sum(xs)
    if real <= 0 or not xs:
        return 1.0
    if len(xs) <= 12:
        sums = [sum(s * x for s, x in zip(signs, xs)) for signs in itertools.product((1, -1), repeat=len(xs))]
    else:
        rng = random.Random(seed)
        sums = [sum(x if rng.random() < 0.5 else -x for x in xs) for _ in range(iters)]
    return sum(v >= real - 1e-9 for v in sums) / len(sums)


def enough(entries, n=MIN_N, days=1):
    return len(entries) >= n and len({e["t"] // DAY_MS for e in entries}) >= days


def candidates(engine, current, base):
    """Every combination of the current values x MULTS that stays inside ai_apply's bounds (except 'no change')."""
    keys = [k for k in ai_apply.EXIT_KEYS[engine] if current.get(k) is not None]
    options = []
    for k in keys:
        vals = {round(current[k] * m, 3) for m in MULTS}
        options.append(sorted(v for v in vals if ai_apply.LIMITS[k][0] <= v <= ai_apply.LIMITS[k][1]
                              and abs(v / base[k] - 1) <= ai_apply.STEP + 1e-9))
    for combo in itertools.product(*options):
        p = {**current, **dict(zip(keys, combo))}
        if p != current:
            yield p


def search(engine, entries, current, base, skip=()):
    """(candidate, evidence) that beat the current values on both halves, or (None, why)."""
    entries = sorted(entries, key=lambda e: e["t"])
    half = len(entries) // 2
    old, new = entries[:half], entries[half:]
    if not (enough(old) and enough(new) and enough(entries, days=MIN_DAYS)):
        days = len({e["t"] // DAY_MS for e in entries})
        return None, f"기록 부족 {len(entries)}건·{days}일"
    best, best_mean = None, 0.0
    today = [outcome(engine, current, e) for e in old]
    changed = lambda p: (sum(p[k] != current[k] for k in p), sum(abs(p[k] / current[k] - 1) for k in p if current[k]))
    for p in sorted(candidates(engine, current, base), key=changed):  # a tie goes to the smallest change
        if p in skip:
            continue
        mean = sum(outcome(engine, p, e) - t for e, t in zip(old, today)) / len(old)
        if mean > best_mean + 1e-9:
            best, best_mean = p, mean
    if best is None:
        return None, "지금 값보다 나은 후보 없음"
    mean, by_day = diffs(engine, best, current, new)
    p_val = day_p(by_day)
    if mean <= 0 or p_val > 0.05:
        return None, f"뒤 기간에서 확인 실패 (차이 {mean:+.3f}%, p={p_val:.2f})"
    return best, {"find_diff": best_mean, "check_diff": mean, "p": p_val, "n": len(entries)}


# ---------- data ----------
def current_values(engine, live):
    path = os.path.join(live, "engine_config", f"{engine}.json")
    if not os.path.exists(path):
        return None
    cfg = json.load(open(path, encoding="utf-8"))
    return {k: ai_apply.value(engine, cfg, k) for k in ai_apply.EXIT_KEYS[engine]}


def rows_for(db, engine, since_ms=0):
    if engine == "pullback":
        sql, args = "source = 'learn' AND engine = 'learn_mom' AND strategy = ?", (PULLBACK_ROWS,)
    else:
        sql, args = "source = 'paper' AND engine = ?", (engine,)
    return [dict(r) for r in db.execute(
        f"SELECT key, symbol, side, opened_ms, entry, extra FROM trades WHERE {sql} AND opened_ms >= ? "
        "AND symbol IS NOT NULL AND symbol != '' AND entry > 0 ORDER BY opened_ms", args + (since_ms,))]


def fetch_paths(db, rows, now_ms, budget):
    """Cache the 30 h of 5m candles after each entry (and the 15m ATR at it) once -> requests left."""
    for r in rows:
        if budget <= 0:
            break
        if r["opened_ms"] > now_ms - (MAX_BARS + 2) * BAR or \
                db.execute("SELECT 1 FROM paths WHERE key = ?", (r["key"],)).fetchone():
            continue
        try:
            bars = [[float(x) for x in k[1:5]] for k in
                    ai_db.klines(r["symbol"], "5m", MAX_BARS, start=r["opened_ms"])]
            k15 = ai_db.klines(r["symbol"], "15m", 99, end=r["opened_ms"] - 1)
            atr = ce._atr(*([float(k[j]) for k in k15] for j in (2, 3, 4)))[-1]
        except Exception:  # delisted coin / network: an empty path marks it as unusable
            bars, atr = [], 0.0
        db.execute("INSERT OR REPLACE INTO paths VALUES (?, ?, ?)",
                   (r["key"], atr if atr == atr else 0.0, json.dumps(bars)))
        db.commit()
        budget -= 1
        time.sleep(FETCH_SLEEP)
    return budget


def entries_for(db, engine, rows):
    out = []
    for r in rows:
        p = db.execute("SELECT atr, bars FROM paths WHERE key = ?", (r["key"],)).fetchone()
        bars = json.loads(p["bars"]) if p else []
        if not bars:
            continue
        e = {"t": r["opened_ms"], "side": r["side"], "px": r["entry"], "bars": bars, "atr": p["atr"]}
        if engine == "pullback":  # the record's own stop %, and its ATR % (tp = TP_ATR x ATR%)
            x = json.loads(r["extra"] or "{}")
            if not x.get("sl") or not x.get("tp"):
                continue
            e["sl"], e["atr"] = x["sl"], x["tp"] / strategy.TP_ATR / 100 * r["entry"]
        if e["atr"] > 0:
            out.append(e)
    return out


# ---------- requests and experiments ----------
def ask(outbox, engine, now, **body):
    rid = f"{int(now)}-{engine}-{'revert' if body.get('revert') else '-'.join(sorted(body.get('set', {})))}"
    path = os.path.join(outbox, f"request-{rid}.json")
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump({"id": rid, "engine": engine, **body}, fh, ensure_ascii=False)
    os.replace(path + ".tmp", path)
    return rid


def experiment_step(db, engine, entries, current, base, applied, outbox, now):
    """Move the engine's open exit experiment one step, or search for a new one. -> status line."""
    rows = [dict(r) for r in db.execute("SELECT * FROM experiments WHERE kind = 'exit' ORDER BY id")]
    mine = [dict(r, params=json.loads(r["params"])) for r in rows if json.loads(r["params"])["engine"] == engine]
    live = next((x for x in reversed(mine) if x["verdict"] in ("shadow", "requested", "applied")), None)

    def mark(verdict, paper=None):
        db.execute("UPDATE experiments SET verdict = ?, paper = COALESCE(?, paper) WHERE id = ?",
                   (verdict, json.dumps(paper) if paper else None, live["id"]))
        db.commit()

    if live:
        old, new, rid = live["params"]["base"], live["params"]["cand"], live["params"].get("request")
        decision = applied.get(rid)
        if live["verdict"] == "requested":
            if not decision:
                return f"{engine}: 봇에 변경 요청, 적용 대기"
            mark("applied" if decision["status"] == "applied" else "rejected")
            return f"{engine}: 봇이 {'적용함' if decision['status'] == 'applied' else '거절함'}"
        if live["verdict"] == "applied":
            if applied.get("revert-of-" + rid):
                mark("reverted")
                return f"{engine}: 되돌려짐"
            after = [e for e in entries if e["t"] >= decision["time"] * 1000]
            if enough(after):
                mean, by_day = diffs(engine, old, new, after)
                if mean > 0 and day_p(by_day) <= 0.1:
                    ask(outbox, engine, now, revert=rid, reason=f"바꾼 뒤 {len(after)}건에서 이전 값이 건당 {mean:+.3f}% 나음")
                    mark("reverted", {"after_n": len(after), "old_better": mean})
                    return f"{engine}: 성적이 나빠 되돌림 요청"
            if now - decision["time"] > KEEP_AFTER_DAYS * 86400:
                mark("kept")
                return f"{engine}: 30일 유지, 확정"
            return f"{engine}: 적용 후 관찰 중 ({len(after)}건)"
        fwd = [e for e in entries if e["t"] >= live["created"] * 1000]
        if not enough(fwd):
            return f"{engine}: 후보 모의 관찰 중 ({len(fwd)}/{MIN_N}건)"
        mean, by_day = diffs(engine, new, old, fwd)
        p_val = day_p(by_day)
        stats = {"n": len(fwd), "diff": mean, "p": p_val}
        if current != old:
            mark("failed", stats)
            return f"{engine}: 그 사이 설정이 바뀌어 후보 폐기"
        if mean > 0 and p_val <= 0.1:
            change = {k: v for k, v in new.items() if v != old[k]}
            rid = ask(outbox, engine, now, set=change,
                      reason=f"모의 관찰 {len(fwd)}건에서 건당 {mean:+.3f}% 나음 (p={p_val:.2f})")
            db.execute("UPDATE experiments SET params = ? WHERE id = ?",
                       (json.dumps({**live["params"], "request": rid}), live["id"]))
            mark("requested", stats)
            return f"{engine}: 모의 통과, 적용 요청 {change}"
        if mean <= 0 or len(fwd) >= 2 * MIN_N:
            mark("failed", stats)
            return f"{engine}: 모의 탈락 (차이 {mean:+.3f}%, p={p_val:.2f})"
        return f"{engine}: 후보 모의 관찰 중 ({len(fwd)}건, 아직 불확실)"

    skip = [x["params"]["cand"] for x in mine if x["verdict"] in ("failed", "reverted", "rejected")
            and now - x["created"] < RETRY_DAYS * 86400]
    cand, info = search(engine, entries, current, base, skip)
    if cand is None:
        return f"{engine}: {info}"
    change = {k: v for k, v in cand.items() if v != current[k]}
    rid = ask(outbox, engine, now, set=change, reason=f"기록 {info['n']}건: 앞 절반에서 고른 값이 뒤 절반에서 건당 "
                                                     f"{info['check_diff']:+.3f}% 나음 (p={info['p']:.2f})")
    db.execute("INSERT INTO experiments (created, kind, params, backtest, verdict) VALUES (?, 'exit', ?, ?, 'requested')",
               (int(now), json.dumps({"engine": engine, "base": current, "cand": cand, "request": rid}), json.dumps(info)))
    db.commit()
    return f"{engine}: 새 값 {change} 적용 요청 (확인 기간 {info['check_diff']:+.3f}%)"


def regime_blocks(db, now_ms):
    """{engine: {side: [states]}} from the last 60 days of each engine's records (see the module docstring)."""
    rows = db.execute(
        "SELECT CASE WHEN source = 'paper' THEN engine WHEN engine = 'learn_short' THEN 'short_engine' ELSE 'pullback' END "
        "g, side, regime, vol, net_pct, opened_ms FROM trades WHERE net_pct IS NOT NULL AND opened_ms >= ? AND "
        "(source = 'paper' OR engine = 'learn_short' OR (engine = 'learn_mom' AND strategy = ?))",
        (now_ms - 60 * DAY_MS, PULLBACK_ROWS)).fetchall()
    out = defaultdict(lambda: {"LONG": [], "SHORT": []})
    days = defaultdict(set)
    for field in ("regime", "vol"):
        data = [((r["g"], r["side"]), r[field], r["net_pct"]) for r in rows if r["g"] in ai_apply.BLOCKABLE]
        for r in rows:
            days[(r["g"], r["side"], r[field])].add(r["opened_ms"] // DAY_MS)
        for (g, side), state, n, inside, other, p_val in ai_analyst.regime_effects(data, shuffles=500):
            if state in ai_apply.LABELS and inside < 0 and inside < other and len(days[(g, side, state)]) >= MIN_DAYS:
                out[g][side].append(state)
    return {g: {s: sorted(v) for s, v in sides.items() if v} for g, sides in out.items()}


def regime_step(db, live, applied_log, outbox, now):
    """Ask the bot to change an engine's block list when the evidence differs from what it has. -> status lines."""
    wanted, lines = regime_blocks(db, int(now * 1000)), []
    for engine in ai_apply.BLOCKABLE:
        path = os.path.join(live, "engine_config", f"{engine}.json")
        if not os.path.exists(path):
            continue
        have = json.load(open(path, encoding="utf-8")).get("block_regimes", {})
        have = {s: sorted(v) for s, v in have.items() if v}
        want = wanted.get(engine, {})
        if have == want or any(r["engine"] == engine and now - r["time"] < ai_apply.DAY
                               and "block_regimes" in r.get("after", {}) for r in applied_log):
            continue
        why = "; ".join(f"{'롱' if s == 'LONG' else '숏'} {', '.join(v)}에서 손실" for s, v in want.items()) \
            or "더 이상 뚜렷한 손실 상황이 없어 제한 해제"
        ask(outbox, engine, now, set={"block_regimes": want}, reason=why)
        lines.append(f"{engine}: 시장 상황 제한 변경 요청 ({why})")
    return lines


def run(db, live, outbox, now=None):
    now = now or time.time()
    log = ai_apply.history(os.path.join(live, "ai_applied.jsonl"))
    applied = {r["id"]: r for r in log if r["status"] in ("applied", "rejected")}
    applied.update({"revert-of-" + r["of"]: r for r in log if r["status"] == "reverted"})
    lines, budget = [], FETCH_PER_RUN
    for engine in ai_apply.EXIT_KEYS:
        current = current_values(engine, live)
        if current is None:
            continue
        rows = rows_for(db, engine, int(now * 1000) - WINDOW_DAYS * DAY_MS)
        budget = fetch_paths(db, rows, int(now * 1000), budget)
        first = {}
        for r in log:  # baseline: the values before the AI's first change (same rule as the bot)
            if r["engine"] == engine and r["status"] == "applied":
                for k, v in r["before"].items():
                    first.setdefault(k, v)
        lines.append(experiment_step(db, engine, entries_for(db, engine, rows), current, {**current, **first},
                                     applied, outbox, now))
    waiting = [x for x in lines if ": 기록 부족 " in x]
    if waiting:  # one line in the daily report, not one per engine
        lines = [x for x in lines if x not in waiting] + [
            f"기록 모으는 중 (조정하려면 {2 * MIN_N}건·{MIN_DAYS}일 필요): "
            + ", ".join(x.replace(": 기록 부족", "") for x in waiting)]
    return lines + regime_step(db, live, log, outbox, now)


if __name__ == "__main__":
    db = ai_db.connect()
    with ai_db.run(db, "tune") as r:
        out = run(db, ai_db.LIVE, ai_db.OUTBOX)
        r.detail = "\n".join(out)
        print(r.detail)
