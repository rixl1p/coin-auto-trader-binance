"""Data agent (AUTONOMY_PLAN.md, spec 2A): every finished trade into ai.db `trades`, from the bot's state copy.
  live   trades_full.jsonl (fills, fees, funding; from 2026-11-30) or trades.csv (older), + trades_ctx.jsonl
  paper  paper_<engine>.json closed trades (they carry MFE / MAE and the exit reason already)
  learn  learn*.json settled learning records (many thousands; result only, no enrichment)
Live and paper trades are then enriched from public klines: 15m RSI14, ATR14 %, Supertrend(10,3) direction, 1h / 4h
EMA20-50 trend at entry, MFE / MAE on 1m candles while open (live), the market regime, and a loss tag:
  청산 후 반등    after the exit, price went 1%+ past the entry the trade's way within 4h (exit too early)
  진입 직후 역행   never 0.3% in profit (entry timing / direction)
  수익 반납       was 1%+ in profit, closed at a loss (exit / trailing)
  기타 손실"""
import csv
import glob
import json
import os
import time
from datetime import datetime, timezone

import ai_db
import ai_market
import btc_signal
import combo_engine as ce
import tv_engine as te

M1, M15, H = 60_000, 900_000, 3_600_000


def _year_ms(mmdd_hm, ref_ms):
    """'11-27 07:36' (UTC, no year) -> ms, in the latest year that is not after ref_ms."""
    y = datetime.fromtimestamp(ref_ms / 1000, timezone.utc).year
    for yy in (y, y - 1):
        ms = int(datetime.strptime(f"{yy}-{mmdd_hm}", "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).timestamp() * 1000)
        if ms <= ref_ms + 86_400_000:
            return ms
    return ms


def live_rows(d, now_ms):
    rows = {}
    path = os.path.join(d, "trades.csv")
    if os.path.exists(path):
        for r in csv.DictReader(open(path, encoding="utf-8")):
            o = _year_ms(r["opened_utc"], now_ms)
            rows[(r["symbol"], o // M1)] = {
                "source": "live", "strategy": r["strategy"], "symbol": r["symbol"], "side": r["side"],
                "opened_ms": o, "closed_ms": _year_ms(r["closed_utc"], now_ms), "entry": float(r["entry"] or 0) or None,
                "stop": float(r["stop"] or 0) or None, "take": float(r["take"] or 0) or None,
                "lev": int(r["lev"]) if r["lev"].isdigit() else None, "pnl_usdt": float(r["pnl_usdt"])}
    path = os.path.join(d, "trades_full.jsonl")
    for line in open(path, encoding="utf-8") if os.path.exists(path) else ():
        j = json.loads(line)
        key = (j["symbol"], (j["opened"] - 60_000) // M1)  # trades.csv keeps the time 60 s before the entry
        new = {"source": "live", "symbol": j["symbol"], "side": j.get("side"),
                     "strategy": j.get("strategy"), "engine": j.get("engine"), "opened_ms": j["opened"],
                     "closed_ms": j["closed"], "entry": float(j["entry"]) if j.get("entry") else None,
                     "stop": j.get("stop"), "take": j.get("take"), "lev": j.get("lev"), "pnl_usdt": j["pnl_usdt"],
                     "fill_entry": j.get("fill_entry"), "fill_exit": j.get("fill_exit"), "qty": j.get("qty"),
                     "fee_usdt": j.get("fee_usdt"), "funding_usdt": j.get("funding_usdt"), "extra": {"ctx": j.get("ctx")}}
        rows[key] = {**rows.get(key, {}), **{k: v for k, v in new.items() if v is not None}}  # csv fills the gaps
    for r in rows.values():
        r["key"] = f"live:{r['symbol']}:{r['opened_ms'] // M1}"
        if r.get("fill_entry") and r.get("entry"):
            s = 1 if r["side"] == "LONG" else -1
            r["slip_pct"] = round(s * (r["fill_entry"] / r["entry"] - 1) * 100, 4)  # + = filled worse than signalled
        if r.get("fill_entry") and r.get("fill_exit"):
            s = 1 if r["side"] == "LONG" else -1
            r["exit"] = r["fill_exit"]
            r["net_pct"] = round(s * (r["fill_exit"] / r["fill_entry"] - 1) * 100, 4)
    return list(rows.values())


def paper_rows(d):
    out = []
    for path in glob.glob(os.path.join(d, "paper_*.json")):
        engine = os.path.basename(path)[6:-5]
        for p in json.load(open(path, encoding="utf-8")).get("closed", []):
            out.append({"key": f"paper:{engine}:{p.get('sym', p.get('symbol', ''))}:{int(p['t']) // M1}:{p['side']}",
                        "source": "paper", "engine": engine, "strategy": p.get("entry_type"),
                        "symbol": p.get("sym") or p.get("symbol"), "side": p["side"], "opened_ms": int(p["t"]),
                        "closed_ms": int(p.get("exit_t") or p.get("checked") or p["t"]), "entry": p["px"],
                        "exit": p.get("exit_px"), "stop": p.get("stop0"), "take": p.get("take"), "net_pct": p.get("net"),
                        "mfe_pct": p.get("mfe"), "mae_pct": p.get("mae"), "exit_why": p.get("why"),
                        "extra": {"ctx": p.get("ctx"), "reason": p.get("reason")}})
    return out


def learn_rows(d):
    out = []
    for path in glob.glob(os.path.join(d, "learn*.json")):
        name = os.path.basename(path)[:-5]
        for p in json.load(open(path, encoding="utf-8")):
            if p.get("res") is None or p.get("r") is None:
                continue
            out.append({"key": f"{name}:{p['sym']}:{int(p['t']) // M1}:{p.get('strategy')}:{p.get('side')}",
                        "source": "learn", "engine": name, "strategy": p.get("strategy"), "symbol": p["sym"],
                        "side": p.get("side"), "opened_ms": int(p["t"]), "entry": p.get("px"),
                        "net_pct": p.get("r"), "exit_why": p.get("res"),
                        "extra": {k: p.get(k) for k in ("entry_type", "score", "gate", "live", "tp", "sl", "timing")
                                  if k in p}})
    return out


COLS = ["key", "source", "engine", "strategy", "symbol", "side", "opened_ms", "closed_ms", "entry", "exit", "fill_entry",
        "fill_exit", "stop", "take", "lev", "qty", "pnl_usdt", "net_pct", "fee_usdt", "funding_usdt", "slip_pct",
        "mfe_pct", "mae_pct", "exit_why", "extra"]


def store(db, rows):
    """Insert new rows; on a live row seen again, refresh its fields but keep the enrichment."""
    for r in rows:
        vals = [json.dumps(r[c], ensure_ascii=False) if c == "extra" and c in r else r.get(c) for c in COLS]
        db.execute(f"INSERT INTO trades ({', '.join(COLS)}) VALUES ({', '.join('?' * len(COLS))}) ON CONFLICT(key) DO UPDATE SET "
                   + ", ".join(f"{c} = COALESCE(excluded.{c}, {c})" for c in COLS[1:]), vals)
    db.commit()


def indicators(symbol, opened_ms):
    """15m RSI / ATR% / Supertrend and 1h / 4h trend (+1 / -1 / 0) from the candles closed before the entry."""
    k15 = ai_db.klines(symbol, "15m", 300, end=opened_ms - 1)
    h, l, c = ([float(r[j]) for r in k15] for j in (2, 3, 4))
    trend = lambda rows: (lambda cc: (lambda e20, e50: (cc[-1] > e50[-1] and e20[-1] > e50[-1]) - (cc[-1] < e50[-1] and e20[-1] < e50[-1]))(
        te.ema(cc, 20), te.ema(cc, 50)))([float(r[4]) for r in rows])
    return {"rsi15": round(ce._rsi(c)[-1], 2), "atr15_pct": round(ce._atr(h, l, c)[-1] / c[-1] * 100, 4),
            "st15": btc_signal.st_dir(h, l, c)[-1],
            "trend1h": trend(ai_db.klines(symbol, "1h", 120, end=opened_ms - 1)),
            "trend4h": trend(ai_db.klines(symbol, "4h", 120, end=opened_ms - 1))}


def excursion(symbol, side, entry, opened_ms, closed_ms):
    """Best / worst move in % from entry while the trade was open (1m candles, the trade's way)."""
    k = ai_db.klines(symbol, "1m", 1500, start=opened_ms, end=closed_ms)
    if not k or not entry:
        return None, None
    hi, lo = max(float(r[2]) for r in k), min(float(r[3]) for r in k)
    up, dn = (hi / entry - 1) * 100, (lo / entry - 1) * 100
    return (round(up, 3), round(dn, 3)) if side == "LONG" else (round(-dn, 3), round(-up, 3))


def loss_tag(r, after_best):
    res = r["net_pct"] if r["net_pct"] is not None else r["pnl_usdt"]
    if res is None or res >= 0:
        return None
    if after_best is not None and after_best >= 1:
        return "청산 후 반등"
    if r["mfe_pct"] is not None and r["mfe_pct"] < 0.3:
        return "진입 직후 역행"
    if r["mfe_pct"] is not None and r["mfe_pct"] >= 1:
        return "수익 반납"
    return "기타 손실"


def enrich(db, limit=120):
    """Indicators, regime, excursion and loss tag for live / paper trades not enriched yet (newest first)."""
    done = 0
    for r in db.execute("SELECT * FROM trades WHERE enriched = 0 AND source IN ('live', 'paper') AND closed_ms IS NOT NULL AND symbol IS NOT NULL "
                        "ORDER BY source = 'live' DESC, opened_ms DESC LIMIT ?", (limit,)).fetchall():
        r = dict(r)
        try:
            ind = indicators(r["symbol"], r["opened_ms"])
            if r["source"] == "live" and r["mfe_pct"] is None:
                r["mfe_pct"], r["mae_pct"] = excursion(r["symbol"], r["side"], r["fill_entry"] or r["entry"],
                                                       r["opened_ms"], r["closed_ms"])
            after = excursion(r["symbol"], r["side"], r["fill_entry"] or r["entry"], r["closed_ms"],
                              r["closed_ms"] + 4 * H)[0] if r["closed_ms"] + 4 * H < time.time() * 1000 else None
            reg = ai_market.at(db, r["opened_ms"])
            db.execute("UPDATE trades SET rsi15 = ?, atr15_pct = ?, st15 = ?, trend1h = ?, trend4h = ?, mfe_pct = ?, "
                       "mae_pct = ?, regime = ?, vol = ?, loss_tag = ?, enriched = 1 WHERE key = ?",
                       (ind["rsi15"], ind["atr15_pct"], ind["st15"], ind["trend1h"], ind["trend4h"], r["mfe_pct"],
                        r["mae_pct"], reg["label"] if reg else None, reg["vol"] if reg else None, loss_tag(r, after),
                        r["key"]))
            done += 1
        except Exception as e:  # a delisted coin or a network error: mark and move on
            db.execute("UPDATE trades SET enriched = -1, extra = json_set(COALESCE(extra, '{}'), '$.enrich_error', ?) "
                       "WHERE key = ?", (str(e)[:200], r["key"]))
        db.commit()
    # every other row (learning, paper without a symbol): the regime only, from the table
    db.execute("UPDATE trades SET regime = (SELECT label FROM regimes WHERE hour_ms <= trades.opened_ms - 3600000 "
               "ORDER BY hour_ms DESC LIMIT 1), vol = (SELECT vol FROM regimes WHERE hour_ms <= trades.opened_ms - "
               "3600000 ORDER BY hour_ms DESC LIMIT 1) WHERE regime IS NULL")
    db.commit()
    return done


def import_deploys(db, d):
    path = os.path.join(d, "deploy_log.tsv")
    for line in open(path, encoding="utf-8") if os.path.exists(path) else ():
        p = line.rstrip("\n").split("\t")
        if len(p) >= 4:
            db.execute("INSERT OR IGNORE INTO deployments VALUES (?, ?, ?, ?, ?)", (p + [""])[:5])
    db.commit()


def update(db, d=ai_db.LIVE):
    now = int(time.time() * 1000)
    rows = live_rows(d, now) + paper_rows(d) + learn_rows(d)
    store(db, rows)
    import_deploys(db, d)
    return len(rows), enrich(db)


if __name__ == "__main__":
    db = ai_db.connect()
    with ai_db.run(db, "data") as r:
        n, e = update(db)
        r.detail = f"{n} trades read, {e} enriched"
        print(r.detail)
