"""Momentum-chasing entries for the live bot, tried after the pullback strategy (strategy.py) finds nothing.
Chasing is not blocked as such; instead each entry must leave a net reward/risk worth taking.
 A breakout momentum (1m): close beyond the 20-candle high/low on 1.5x volume, RSI7 55-80, CVD with it, and the
   20-candle range still leaves net reward/risk >= 1.5.
 B volume expansion (1m): volume up 3 candles in a row and >= 2x average, EMA9 vs EMA20, price and CVD with it, the
   aggressive side taking > 55% and growing.
 C trend continuation (5m): EMA9 > EMA20 > EMA50, ADX >= 20, RSI14 55-80, beyond VWAP, rising highs and lows, then
   a break out of a short sideways pause.
RSI over 70 (under 30 for shorts) never blocks a trade by itself. Exits: stop, 2R target, time limit (A/B 60 min,
C 4h). Built to match research_mom.py, which backtests the same rules. k = bot.klines() rows (closed candles)."""
from indicators import adx, atr, ema, rsi

COST_PCT = 2 * (0.05 + 0.02)  # taker fee + slippage, both fills
MIN_STOP_PCT = 0.3            # tighter stops are mostly noise and fees


def _cols(rows):
    return ([float(r[1]) for r in rows], [float(r[2]) for r in rows], [float(r[3]) for r in rows],
            [float(r[4]) for r in rows], [float(r[5]) for r in rows], [float(r[10]) for r in rows],
            [float(r[7]) for r in rows])


def _plan(name, s, price, stop, hold_min, adx_value=0.0):
    risk_pct = abs(price - stop) / price * 100
    if risk_pct < MIN_STOP_PCT:
        return None
    return {"strategy": name, "side": "LONG" if s > 0 else "SHORT", "stop_pct": round(risk_pct, 3),
            "tp_pct": round(2 * risk_pct, 3), "hold_min": hold_min, "adx": adx_value}


def breakout(k1, s):
    o, h, l, c, v, tb, qv = _cols(k1)
    level = max(h[-21:-1]) if s > 0 else min(l[-21:-1])
    r = rsi(c, 7)
    r = r if s > 0 else 100 - r
    cvd3 = sum(2 * a - b for a, b in zip(tb[-3:], qv[-3:]))  # CVD change over the last 3 candles
    if not (s * (c[-1] - level) > 0 and v[-1] >= 1.5 * sum(v[-21:-1]) / 20 and 55 <= r <= 80 and s * cvd3 > 0):
        return None
    a = atr(h, l, c)
    stop = level - s * a
    floor = min(l[-21:-1]) if s > 0 else max(h[-21:-1])
    room = level + s * abs(level - floor)  # measured move: the 20-candle range projected from the level
    risk = abs(c[-1] - stop)
    if not risk or (s * (room - c[-1]) / c[-1] * 100 - COST_PCT) / (risk / c[-1] * 100 + COST_PCT) < 1.5:
        return None
    return _plan("A breakout", s, c[-1], stop, 60)


def volume_expansion(k1, s):
    o, h, l, c, v, tb, qv = _cols(k1)
    e9, e20 = ema(c, 9)[-1], ema(c, 20)[-1]
    br, br_prev = tb[-1] / (qv[-1] or 1), tb[-2] / (qv[-2] or 1)
    cvd3 = sum(2 * a - b for a, b in zip(tb[-3:], qv[-3:]))
    if not (v[-3] < v[-2] < v[-1] and v[-1] >= 2 * sum(v[-21:-1]) / 20 and s * (e9 - e20) > 0
            and s * (c[-1] - c[-4]) > 0 and s * cvd3 > 0 and (br if s > 0 else 1 - br) > 0.55 and s * (br - br_prev) > 0):
        return None
    stop = (min(l[-5:]) if s > 0 else max(h[-5:])) - s * 0.2 * atr(h, l, c)
    return _plan("B volume", s, c[-1], stop, 60)


def continuation(k5, s):
    o, h, l, c, v, tb, qv = _cols(k5)
    e9, e20, e50 = ema(c, 9)[-1], ema(c, 20)[-1], ema(c, 50)[-1]
    if e50 is None:
        return None
    x, r, a = adx(h, l, c), rsi(c, 14), atr(h, l, c)
    r = r if s > 0 else 100 - r
    day = int(k5[-1][0]) // 86_400_000
    today = [i for i in range(len(k5)) if int(k5[i][0]) // 86_400_000 == day]  # VWAP since 00:00 UTC
    pv = sum((h[i] + l[i] + c[i]) / 3 * v[i] for i in today)
    vw = pv / (sum(v[i] for i in today) or 1)
    hs, ls = h[-31:-7], l[-31:-7]
    hh_hl = s * (max(hs[12:]) - max(hs[:12])) > 0 and s * (min(ls[12:]) - min(ls[:12])) > 0
    box_h, box_l = max(h[-7:-1]), min(l[-7:-1])
    if not (s * (e9 - e20) > 0 and s * (e20 - e50) > 0 and x >= 20 and 55 <= r <= 80 and s * (c[-1] - vw) > 0
            and hh_hl and box_h - box_l <= 1.5 * a and s * (c[-1] - (box_h if s > 0 else box_l)) > 0):
        return None
    stop = (box_l if s > 0 else box_h) - s * 0.2 * a
    return _plan("C continuation", s, c[-1], stop, 240, x)


def signals(k, btc_move15):
    """Every momentum setup on this coin now, A then B then C. BTC moving 0.8%+ against a side in 15 min blocks it."""
    out = []
    for s in (1, -1):
        if s * btc_move15 < -0.8:
            continue
        for plan in (breakout(k["1m"], s), volume_expansion(k["1m"], s), continuation(k["5m"], s)):
            if plan:
                out.append(plan)
    return out


# owner 2026-11-29: stop paper-recording setups that kept losing (learn_mom.json, 2 days: both halves negative or win < 33%)
RETIRED = {("A breakout", "LONG"), ("A breakout", "SHORT"), ("B volume", "LONG"), ("C continuation", "LONG"),
           ("rally TP5/SL2.5", "LONG"),
           ("B volume", "SHORT")}  # 2026-11-30: 2,897 records, later half 40% win -0.09%
RALLY_PCT, RALLY_QUIET_24H = 4.0, 3.0  # research_rally.py: the one rally case positive in both periods


def rally(k):
    """Paper only (owner's idea 2026-11-28, never traded): a quiet coin's first rally - 4%+ in the last closed 5m
    candle or the last three, 24h change under +3% - recorded two ways for /learn: held 4 hours, and take-profit 5% /
    stop 2.5%. research_rally.py: held 4h it made +0.63% / +0.33% (recent 90 / older 103 days) but lost with stops."""
    o5, c5 = [float(r[1]) for r in k["5m"][-3:]], [float(r[4]) for r in k["5m"][-3:]]
    gain = max(c5[-1] / o5[-1] - 1, c5[-1] / o5[0] - 1) * 100
    move24 = (c5[-1] / float(k["1h"][-25][4]) - 1) * 100
    if gain < RALLY_PCT or move24 >= RALLY_QUIET_24H:
        return []
    return [{"side": "LONG", "strategy": "rally 4h hold", "tp": 50, "sl": 50, "hours": 4},
            {"side": "LONG", "strategy": "rally TP5/SL2.5", "tp": 5, "sl": 2.5, "hours": 4}]
