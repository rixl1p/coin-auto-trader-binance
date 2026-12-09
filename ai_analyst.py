"""Analyst agent (AUTONOMY_PLAN.md phase 2, spec 2A/2B): a daily report from ai.db, saved in `reports`, written to the
outbox for the bot to send by Telegram, and turned into `hypotheses` for the strategy agent.
  - live trades (7 days / all): result, win rate, fees, slippage, by strategy, loss causes
  - every engine and learning strategy by market state: only differences larger than 95% of label shuffles are
    reported (most splits of small samples are noise, as the research so far showed)
  - entry conditions of live + paper trades (1h trend with / against, 15m Supertrend with / against)"""
import json
import os
import random
import time
from collections import defaultdict

import ai_db

DAY = 86_400_000
MIN_N = 30


def stats(xs):
    n = len(xs)
    return {"n": n, "win": sum(x > 0 for x in xs) / n if n else 0, "avg": sum(xs) / n if n else 0, "sum": sum(xs)}


def regime_effects(rows, shuffles=200, seed=7):
    """rows: [(group, regime, result)] -> [(group, regime, n, avg in regime, avg elsewhere, p)]: per group, each regime
    with MIN_N+ trades whose average differs from the rest of the group by more than in 95% of label shuffles."""
    by = defaultdict(list)
    for g, reg, x in rows:
        if reg is not None and x is not None:
            by[g].append((reg, x))
    rng, out = random.Random(seed), []
    for g, items in by.items():
        regs = sorted({r for r, _ in items})
        if len(items) < 2 * MIN_N or len(regs) < 2:
            continue
        xs = [x for _, x in items]
        total, n_all = sum(xs), len(xs)

        def gaps(labels):
            s, c = defaultdict(float), defaultdict(int)
            for r, x in zip(labels, xs):
                s[r] += x
                c[r] += 1
            return {r: (s[r] / c[r] - (total - s[r]) / (n_all - c[r])) for r in c if c[r] >= MIN_N and c[r] < n_all}

        real = gaps([r for r, _ in items])
        labels = [r for r, _ in items]
        null = []
        for _ in range(shuffles):
            rng.shuffle(labels)
            null.append(max((abs(v) for v in gaps(labels).values()), default=0))
        for r, gap in real.items():
            p = sum(v >= abs(gap) for v in null) / shuffles
            if p <= 0.05:
                inside = [x for rr, x in items if rr == r]
                out.append((g, r, len(inside), sum(inside) / len(inside), (total - sum(inside)) / (n_all - len(inside)), p))
    return out


def report(db, now_ms=None):
    now_ms = now_ms or int(time.time() * 1000)
    q = lambda sql, *a: [dict(r) for r in db.execute(sql, a).fetchall()]
    lines, data = [f"🤖 AI 일일 분석 ({time.strftime('%m-%d', time.gmtime(now_ms / 1000 + 9 * 3600))})"], {}

    live = q("SELECT * FROM trades WHERE source = 'live' ORDER BY closed_ms")
    week = [r for r in live if (r["closed_ms"] or 0) >= now_ms - 7 * DAY]
    for name, rows in (("최근 7일", week), ("전체", live)):
        s = stats([r["pnl_usdt"] or 0 for r in rows])
        fee = sum(r["fee_usdt"] or 0 for r in rows)
        lines.append(f"• 실거래 {name}: {s['n']}건, 승률 {s['win']:.0%}, 손익 {s['sum']:+.2f} USDT" + (f", 수수료 {fee:+.2f}" if fee else ""))
        data[f"live_{name}"] = s
    slips = [r["slip_pct"] for r in live if r["slip_pct"] is not None]
    if slips:
        lines.append(f"  평균 슬리피지 {sum(slips) / len(slips):+.3f}% ({len(slips)}건, +는 불리하게 체결)")
    by_strat = defaultdict(list)
    for r in live:
        by_strat[(r["strategy"] or "?").split(" / ")[0][:24]].append(r["pnl_usdt"] or 0)
    lines.append("• 실거래 전략별: " + ", ".join(f"{k} {len(v)}건 {sum(v):+.1f}" for k, v in sorted(by_strat.items(), key=lambda kv: sum(kv[1]))))
    tags = defaultdict(list)
    for r in live:
        if r["loss_tag"]:
            tags[r["loss_tag"]].append(r["pnl_usdt"] or 0)
    if tags:
        lines.append("• 손실 원인: " + ", ".join(f"{k} {len(v)}건 {sum(v):+.1f}" for k, v in sorted(tags.items(), key=lambda kv: sum(kv[1]))))
    data["loss_tags"] = {k: [len(v), sum(v)] for k, v in tags.items()}

    eng = q("SELECT engine, COUNT(*) n, AVG(net_pct > 0) win, AVG(net_pct) avg FROM trades WHERE source = 'paper' "
            "AND closed_ms >= ? GROUP BY engine ORDER BY avg DESC", now_ms - 7 * DAY)
    if eng:
        lines.append("• 모의 엔진 7일: " + ", ".join(f"{e['engine']} {e['n']}건 {e['avg']:+.2f}%" for e in eng))

    base = q("SELECT source, engine, strategy, side, regime, vol, net_pct FROM trades WHERE source IN ('paper', 'learn')")
    grp = lambda r: (r["source"], r["engine"], r["strategy"] if r["source"] == "learn" else "", r["side"])
    effects = sorted(regime_effects([(grp(r), r["regime"], r["net_pct"]) for r in base]) +
                     regime_effects([(grp(r), r["vol"], r["net_pct"]) for r in base]), key=lambda e: e[3] - e[4])
    data["regime_effects"] = [list(e) for e in effects]
    if effects:
        lines.append("• 시장 상황별 차이 (운으로 나올 확률 5% 이하만):")
        for g, reg, n, a_in, a_out, p in effects[:8]:
            lines.append(f"  {' '.join(x for x in g[1:] if x)}: {reg}에서 {n}건 평균 {a_in:+.2f}% (다른 때 {a_out:+.2f}%)")
    else:
        lines.append("• 시장 상황별: 운 수준을 넘는 차이 없음")

    cond = q("SELECT side, trend1h, st15, net_pct, pnl_usdt FROM trades WHERE source IN ('live', 'paper') AND enriched = 1")
    for label, f in (("1h 추세", "trend1h"), ("15분 Supertrend", "st15")):
        w = [c for c in cond if c[f] is not None and c[f] * (1 if c["side"] == "LONG" else -1) > 0]
        a = [c for c in cond if c[f] is not None and c[f] * (1 if c["side"] == "LONG" else -1) < 0]
        res = lambda xs: stats([(c["net_pct"] if c["net_pct"] is not None else c["pnl_usdt"]) or 0 for c in xs])
        if len(w) + len(a) >= 10:
            sw, sa = res(w), res(a)
            lines.append(f"• 진입 때 {label}: 같은 방향 {sw['n']}건 승률 {sw['win']:.0%} / 반대 {sa['n']}건 승률 {sa['win']:.0%}")
            data[f"cond_{f}"] = [sw, sa]
    last = db.execute("SELECT detail FROM runs WHERE job = 'tune' AND status = 'ok' AND started >= ? ORDER BY id DESC "
                      "LIMIT 1", (now_ms // 1000 - 86400,)).fetchone()
    if last and last["detail"]:
        lines.append("⚙️ 자동 조정:")
        lines += [f"  {x}" for x in last["detail"].splitlines()]
    tries = q("SELECT json_extract(params, '$.writer') w, verdict v, COUNT(*) n FROM experiments WHERE kind = 'strategy' "
              "AND created >= ? GROUP BY w, v", now_ms // 1000 - 86400)
    if tries:
        names = {"failed": "탈락", "proposed": "승인 요청", "review_rejected": "검토 반대", "no_strategy": "못 만듦",
                 "lab_error": "평가 오류"}
        by = {}
        for t in tries:
            by.setdefault(t["w"] or "claude", []).append(f"{names.get(t['v'], t['v'])} {t['n']}")
        lines.append("🧪 전략 경쟁 24시간: " + " / ".join(f"{w} " + ", ".join(v) for w, v in by.items()))
        best = q("SELECT json_extract(params, '$.name') name, json_extract(params, '$.writer') w, "
                 "json_extract(backtest, '$.periods.find.mean') m FROM experiments WHERE kind = 'strategy' AND created >= ? "
                 "AND json_extract(backtest, '$.periods.find.mean') IS NOT NULL ORDER BY m DESC LIMIT 1", now_ms // 1000 - 86400)
        if best:
            lines.append(f"  탐색 기간 최고: {best[0]['name']} ({best[0]['w']}) 평균 {best[0]['m']:+.3f}%")
    board = q("SELECT engine, COUNT(*) n, AVG(net_pct) avg, SUM(net_pct) total FROM trades WHERE source = 'paper' "
              "AND engine LIKE 'ai_%' GROUP BY engine ORDER BY total DESC")
    if board:
        lines.append("🏁 AI 전략 모의 순위: " + ", ".join(f"{b['engine']} {b['n']}건 합 {b['total']:+.1f}%" for b in board))
    errs = q("SELECT job, COUNT(*) n FROM runs WHERE status = 'error' AND started >= ? GROUP BY job", now_ms // 1000 - 86400)
    if errs:
        lines.append("⚠️ 지난 24시간 작업 오류: " + ", ".join(f"{e['job']} {e['n']}번" for e in errs))
    return "\n".join(lines), data, effects


def hypotheses(db, effects, now_ms):
    """A regime where an engine / strategy does clearly worse or better becomes a hypothesis (once per finding)."""
    for g, reg, n, a_in, a_out, p in effects:
        text = f"{' '.join(x for x in g[1:] if x)}: {reg}에서 평균 {a_in:+.2f}% vs 다른 때 {a_out:+.2f}% ({n}건)"
        key = f"regime:{'|'.join(str(x) for x in g)}:{reg}"
        if not db.execute("SELECT 1 FROM hypotheses WHERE json_extract(evidence, '$.key') = ?", (key,)).fetchone():
            db.execute("INSERT INTO hypotheses (created, source, text, status, evidence) VALUES (?, 'analyst', ?, 'new', ?)",
                       (now_ms // 1000, ("피하기: " if a_in < a_out else "집중: ") + text,
                        json.dumps({"key": key, "group": g, "regime": reg, "n": n, "avg_in": a_in, "avg_out": a_out, "p": p},
                                   ensure_ascii=False)))
    db.commit()


if __name__ == "__main__":
    db = ai_db.connect()
    with ai_db.run(db, "analyst") as r:
        now = int(time.time() * 1000)
        text, data, effects = report(db, now)
        day = time.strftime("%Y-%m-%d", time.gmtime(now / 1000 + 9 * 3600))
        db.execute("INSERT OR REPLACE INTO reports VALUES (?, ?, ?, ?)", (day, now // 1000, text, json.dumps(data, ensure_ascii=False)))
        hypotheses(db, effects, now)
        with open(os.path.join(ai_db.OUTBOX, f"report-{day}.txt"), "w", encoding="utf-8") as fh:
            fh.write(text)
        r.detail = f"report {day}, {len(effects)} regime effects"
        print(text)
