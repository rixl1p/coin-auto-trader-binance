"""Momentum-chasing strategies, backtested on their own on 1m candles (with taker-buy volume for CVD):
 A breakout momentum (1m): close above the 20-candle high on 1.5x volume, RSI7 55-80, CVD up, room for net R/R >= 1.5;
   entered right away AND, separately, on a retest of the level within 10 minutes.
 B volume expansion (1m): volume rising 3 candles in a row, >= 2x average, EMA9 > EMA20, price and CVD up, buyers
   taking a growing share.
 C trend continuation (5m): EMA9 > EMA20 > EMA50, ADX >= 20, RSI14 55-80, above VWAP, higher highs and lows, then a
   break out of a short sideways pause.
Shorts mirror. RSI over 70 (under 30) never blocks a trade by itself. Exits: stop / 2R target / time limit, stop first
when a candle touches both; fees 0.05% and slippage 0.02% per fill. BTC moving hard against the trade (15m > 0.8%)
blocks it. Not modelled: spread and order book (no history), funding.
Usage: python research_mom.py [DAYS=30] [COINS=40]"""
import bisect, json, os, sys, time
from multiprocessing import Pool, cpu_count
from statistics import mean
from urllib.request import urlopen

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "history_cache")
BASE = "https://fapi.binance.com"
COST = 2 * (0.05 + 0.02)  # % round trip: taker fee + slippage on both fills


def get(path):
    for attempt in range(4):
        try:
            return json.load(urlopen(BASE + path, timeout=30))
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def candles_1m(sym, days):
    """[open time, o, h, l, c, v, taker buy quote, quote volume] per closed 1m candle, cached 12 hours."""
    path = os.path.join(CACHE, f"{sym}_1m_{days}d.json")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 12 * 3600:
        return path
    end, rows = int(time.time() * 1000), []
    start = end - (days + 1) * 86_400_000
    while start < end:
        batch = get(f"/fapi/v1/klines?symbol={sym}&interval=1m&startTime={start}&limit=1000")
        if not batch:
            break
        rows += [[r[0], float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[10]), float(r[7])]
                 for r in batch if r[6] < end]
        start = batch[-1][0] + 60_000
        time.sleep(0.15)
    os.makedirs(CACHE, exist_ok=True)
    json.dump(rows, open(path, "w"))
    return path


# ---- series indicators (one pass each) ----
def ema_s(x, n):
    out, e, k = [None] * len(x), None, 2 / (n + 1)
    for i, v in enumerate(x):
        if i == n - 1:
            e = sum(x[:n]) / n
        elif i >= n:
            e = v * k + e * (1 - k)
        out[i] = e
    return out


def rsi_s(c, n):
    out, g, l_ = [None] * len(c), 0.0, 0.0
    for i in range(1, len(c)):
        d = c[i] - c[i - 1]
        up, dn = max(d, 0.0), max(-d, 0.0)
        if i <= n:
            g, l_ = g + up / n, l_ + dn / n
        else:
            g, l_ = (g * (n - 1) + up) / n, (l_ * (n - 1) + dn) / n
        if i >= n:
            out[i] = 100.0 if l_ == 0 else 100 - 100 / (1 + g / l_)
    return out


def atr_s(h, l, c, n=14):
    out, a = [None] * len(c), None
    for i in range(1, len(c)):
        tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        a = tr if a is None else (a * (n - 1) + tr) / n
        out[i] = a if i >= n else None
    return out


def adx_s(h, l, c, n=14):
    out, s_tr, s_p, s_m, a = [None] * len(c), 0.0, 0.0, 0.0, None
    for i in range(1, len(c)):
        tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        up, dn = h[i] - h[i - 1], l[i - 1] - l[i]
        p, m = (up if up > dn and up > 0 else 0.0), (dn if dn > up and dn > 0 else 0.0)
        s_tr, s_p, s_m = s_tr - s_tr / n + tr, s_p - s_p / n + p, s_m - s_m / n + m
        if i >= n and s_tr:
            pdi, mdi = 100 * s_p / s_tr, 100 * s_m / s_tr
            dx = 100 * abs(pdi - mdi) / (pdi + mdi) if pdi + mdi else 0.0
            a = dx if a is None else (a * (n - 1) + dx) / n
            out[i] = a if i >= 2 * n else None
    return out


def agg(rows, ms):
    """Aggregate 1m rows into ms candles: (close index in 1m rows, o, h, l, c, v, tbq, qv) for complete candles."""
    out, cur = [], None
    for i, r in enumerate(rows):
        b = r[0] // ms
        if cur and cur[0] != b:
            out.append(cur[1:])
            cur = None
        if not cur:
            cur = [b, i, r[1], r[2], r[3], r[4], r[5], r[6], r[7]]
        else:
            cur[1], cur[3], cur[4], cur[5] = i, max(cur[3], r[2]), min(cur[4], r[3]), r[4]
            cur[6], cur[7], cur[8] = cur[6] + r[5], cur[7] + r[6], cur[8] + r[7]
    return out


def settle(H, L, C, i, s, entry, stop, target, max_min):
    """Walk 1m candles after index i -> (net % after costs, R multiple, minutes held) or None if data ends."""
    risk = abs(entry - stop)
    for j in range(i + 1, min(i + 1 + max_min, len(C))):
        if s * ((L[j] if s > 0 else H[j]) - stop) <= 0:
            px = stop
        elif s * ((H[j] if s > 0 else L[j]) - target) >= 0:
            px = target
        elif j == i + max_min:
            px = C[j]
        else:
            continue
        gross = s * (px / entry - 1) * 100
        return gross - COST, s * (px - entry) / risk if risk else 0, j - i
    return None


def replay(job):
    sym, path, btc_path, start_ms = job
    rows = json.load(open(path))
    T = [r[0] for r in rows]
    O, H, L, C, V, TB, QV = ([r[k] for r in rows] for k in range(1, 8))
    btc = json.load(open(btc_path))
    bT, bC = [r[0] for r in btc], [r[4] for r in btc]
    e9, e20 = ema_s(C, 9), ema_s(C, 20)
    r7, a1 = rsi_s(C, 7), atr_s(H, L, C)
    cvd, tot = [], 0.0
    for tb, qv in zip(TB, QV):
        tot += 2 * tb - qv
        cvd.append(tot)
    # 5m and 15m candles built from the 1m ones
    m5 = agg(rows, 300_000)
    i5 = [x[0] for x in m5]
    o5, h5, l5, c5, v5 = ([x[k] for x in m5] for k in (1, 2, 3, 4, 5))
    E9, E20, E50 = ema_s(c5, 9), ema_s(c5, 20), ema_s(c5, 50)
    R14, A5, X5 = rsi_s(c5, 14), atr_s(h5, l5, c5), adx_s(h5, l5, c5)
    m15 = agg(rows, 900_000)
    i15 = [x[0] for x in m15]
    h15, l15, c15 = ([x[k] for x in m15] for k in (2, 3, 4))
    X15, A15 = adx_s(h15, l15, c15), atr_s(h15, l15, c15)
    vw, pv, vv, day = [], 0.0, 0.0, None  # session VWAP on 5m
    for x in m5:
        t = T[x[0]] // 86_400_000
        if t != day:
            day, pv, vv = t, 0.0, 0.0
        pv, vv = pv + (x[2] + x[3] + x[4]) / 3 * x[5], vv + x[5]
        vw.append(pv / vv if vv else x[4])
    out, busy = [], {}

    def regime(i):
        j = bisect.bisect_right(i15, i) - 1
        if j < 30 or X15[j] is None:
            return "unknown"
        vol = "volatile" if A15[j] / c15[j] * 100 >= 1.2 else ""
        trend = "trend" if X15[j] >= 25 else "range" if X15[j] < 18 else "mixed"
        return trend + ("+volatile" if vol else "")

    def btc_against(i, s):
        k = bisect.bisect_right(bT, T[i]) - 1
        return k >= 15 and s * (bC[k] / bC[k - 15] - 1) * 100 < -0.8

    def book(name, i, s, entry, stop, target, max_min, kind="", extra=None):
        key = (name, kind, s)
        if T[i] < busy.get(key, 0) or btc_against(i, s):
            return
        res = settle(H, L, C, i, s, entry, stop, target, max_min)
        if res is None:
            return
        busy[key] = T[min(i + res[2], len(T) - 1)]
        out.append({"strategy": name, "entry_type": kind, "side": "LONG" if s > 0 else "SHORT", "net": res[0],
                    "R": res[1], "hold": res[2], "regime": regime(i), **(extra or {})})

    for i in range(60, len(C) - 1):
        if T[i] < start_ms or a1[i] is None or r7[i] is None or e20[i] is None:
            continue
        avgv = sum(V[i - 20:i]) / 20 or 1e-9
        for s in (1, -1):
            # A: breakout momentum
            level = max(H[i - 20:i]) if s > 0 else min(L[i - 20:i])
            r = r7[i] if s > 0 else 100 - r7[i]
            if (s * (C[i] - level) > 0 and V[i] >= 1.5 * avgv and 55 <= r <= 80 and s * (cvd[i] - cvd[i - 3]) > 0):
                stop = level - s * a1[i]
                floor = min(L[i - 20:i]) if s > 0 else max(H[i - 20:i])
                room = level + s * abs(level - floor)  # measured move from the 20-candle range
                risk = abs(C[i] - stop)
                if risk and (s * (room - C[i]) / C[i] * 100 - COST) / (risk / C[i] * 100 + COST) >= 1.5:
                    ext = s * (C[i] - level) / a1[i]  # how far past the level, in 1m ATRs
                    book("A breakout", i, s, C[i], stop, C[i] + s * 2 * risk, 60, "immediate", {"ext": ext})
                    for j in range(i + 1, min(i + 11, len(C) - 1)):  # retest within 10 minutes
                        if s * ((L[j] if s > 0 else H[j]) - stop) <= 0:
                            break
                        if s * ((L[j] if s > 0 else H[j]) - (level + s * 0.2 * a1[i])) <= 0 and s * (C[j] - level) > 0:
                            rk = abs(C[j] - stop)
                            book("A breakout", j, s, C[j], stop, C[j] + s * 2 * rk, 60, "retest")
                            break
            # B: volume expansion
            br, br_prev = TB[i] / (QV[i] or 1), TB[i - 1] / (QV[i - 1] or 1)
            if (V[i - 2] < V[i - 1] < V[i] and V[i] >= 2 * avgv and s * (e9[i] - e20[i]) > 0
                    and s * (C[i] - C[i - 3]) > 0 and s * (cvd[i] - cvd[i - 3]) > 0
                    and (br if s > 0 else 1 - br) > 0.55 and (br - br_prev) * s > 0):
                stop = (min(L[i - 4:i + 1]) if s > 0 else max(H[i - 4:i + 1])) - s * 0.2 * a1[i]
                risk = abs(C[i] - stop)
                if risk:
                    book("B volume", i, s, C[i], stop, C[i] + s * 2 * risk, 60, "immediate")
    # C: trend continuation, on each closed 5m candle
    for j in range(60, len(m5) - 1):
        i = i5[j]
        if T[i] < start_ms or None in (E50[j], X5[j], R14[j], A5[j]):
            continue
        for s in (1, -1):
            r = R14[j] if s > 0 else 100 - R14[j]
            hs, ls = h5[j - 30:j - 6], l5[j - 30:j - 6]
            prev_h, prev_l = (max(hs[:12]), min(ls[:12])), (max(hs[12:]), min(ls[12:]))
            hh_hl = s * (prev_l[0] - prev_h[0]) > 0 and s * (prev_l[1] - prev_h[1]) > 0  # later half higher
            box_h, box_l = max(h5[j - 6:j]), min(l5[j - 6:j])
            pause = box_h - box_l <= 1.5 * A5[j]
            brk = s * (c5[j] - (box_h if s > 0 else box_l)) > 0
            if (s * (E9[j] - E20[j]) > 0 and s * (E20[j] - E50[j]) > 0 and X5[j] >= 20 and 55 <= r <= 80
                    and s * (c5[j] - vw[j]) > 0 and hh_hl and pause and brk):
                stop = (box_l if s > 0 else box_h) - s * 0.2 * A5[j]
                risk = abs(c5[j] - stop)
                if risk:
                    book("C continuation", i, s, c5[j], stop, c5[j] + s * 2 * risk, 240, "immediate")
    return out


def summary(xs):
    if not xs:
        return "   0건"
    w = [x for x in xs if x["net"] > 0]
    gl, gw = -sum(x["net"] for x in xs if x["net"] <= 0), sum(x["net"] for x in w)
    streak = cur = 0
    for x in xs:
        cur = cur + 1 if x["net"] <= 0 else 0
        streak = max(streak, cur)
    return (f"{len(xs):5}건 승률 {len(w) / len(xs):4.0%} 순기대값 {mean(x['net'] for x in xs):+.3f}% "
            f"({mean(x['R'] for x in xs):+.2f}R) PF {gw / gl if gl else 99:4.2f} 최대연패 {streak:2} "
            f"평균보유 {mean(x['hold'] for x in xs):4.0f}분")


def main():
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    coins = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    ok = {s["symbol"] for s in get("/fapi/v1/exchangeInfo")["symbols"]
          if s["contractType"] == "PERPETUAL" and s["status"] == "TRADING" and s.get("underlyingType") == "COIN"
          and s["symbol"] not in ("PAXGUSDT", "XAUTUSDT")}
    tickers = [t for t in get("/fapi/v1/ticker/24hr") if t["symbol"] in ok and t["symbol"].endswith("USDT")
               and t["symbol"].isascii()]
    syms = [t["symbol"] for t in sorted(tickers, key=lambda t: -float(t["quoteVolume"]))[:coins]]
    if "BTCUSDT" not in syms:
        syms.insert(0, "BTCUSDT")
    paths = {}
    for n, s in enumerate(syms, 1):
        print(f"[{n}/{len(syms)}] 1m candles {s}", flush=True)
        paths[s] = candles_1m(s, days)
    start = int(time.time() * 1000) - days * 86_400_000
    with Pool(max(1, cpu_count() - 1)) as pool:
        rows = [r for part in pool.map(replay, [(s, paths[s], paths["BTCUSDT"], start) for s in syms]) for r in part]
    print(f"\n{days} days, {len(syms)} coins, momentum strategies on 1m (fees+slippage {COST:.2f}% per trade)\n")
    print("== strategy / entry type / side")
    for name in ("A breakout", "B volume", "C continuation"):
        for kind in sorted({x["entry_type"] for x in rows if x["strategy"] == name}):
            for side in ("LONG", "SHORT", None):
                xs = [x for x in rows if x["strategy"] == name and x["entry_type"] == kind
                      and (side is None or x["side"] == side)]
                print(f"  {name:15} {kind:9} {side or 'both':5} {summary(xs)}")
    print("\n== A breakout, immediate entry, by how far past the level (1m ATRs)")
    for lo, hi in ((0, 0.5), (0.5, 1), (1, 2), (2, 99)):
        print(f"  {lo}-{hi} ATR       {summary([x for x in rows if x['strategy'] == 'A breakout' and x['entry_type'] == 'immediate' and lo <= x['ext'] < hi])}")
    print("\n== by market regime (coin 15m ADX: trend >= 25, range < 18; volatile = 15m ATR >= 1.2%)")
    for name in ("A breakout", "B volume", "C continuation"):
        for reg in sorted({x["regime"] for x in rows}):
            xs = [x for x in rows if x["strategy"] == name and x["regime"] == reg and x["entry_type"] != "retest"]
            if xs:
                print(f"  {name:15} {reg:16} {summary(xs)}")


if __name__ == "__main__":
    main()
