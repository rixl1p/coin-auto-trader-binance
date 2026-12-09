"""Ichimoku cloud and Supertrend as a standalone strategy, on cached candles (run research.py first).
Signals on each closed 1h or 15m candle: cloud breakout (first close beyond the cloud) and cloud bounce (in trend
above/below the cloud, a candle touches the cloud edge and closes back away from it), each also with Supertrend
agreeing. Exits play out on 5m candles. Usage: python research_ichi.py [DAYS=90] [COINS=200]"""
import bisect, sys, time
from multiprocessing import Pool, cpu_count

import research
from backtest import candles, get, stat
from indicators import adx, ema

EXITS = {"+1.5% / -2%": ("pct", 1.5, 2.0, 24, None), "+3% / -3%": ("pct", 3.0, 3.0, 48, None),
         "+1.5% / -6% hold": ("pct", 1.5, 6.0, 72, None)}


def mid(h, l, i, n):
    return (max(h[i - n + 1:i + 1]) + min(l[i - n + 1:i + 1])) / 2 if i >= n - 1 else None


def cloud(h, l):
    """Cloud edges per bar: (top, bottom) from spans A/B computed 26 bars earlier, else None."""
    out = [None] * len(h)
    for i in range(78, len(h)):
        j = i - 26
        t, k, b = mid(h, l, j, 9), mid(h, l, j, 26), mid(h, l, j, 52)
        a = (t + k) / 2
        out[i] = (max(a, b), min(a, b))
    return out


def supertrend_series(h, l, c, n=10, mult=3.0):
    d, fu, fl, a, out = 1, 0.0, 0.0, None, [0] * len(c)
    for i in range(1, len(c)):
        tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        a = tr if a is None else (a * (n - 1) + tr) / n
        m = (h[i] + l[i]) / 2
        bu, bl = m + mult * a, m - mult * a
        fu = bu if bu < fu or c[i - 1] > fu or fu == 0 else fu
        fl = bl if bl > fl or c[i - 1] < fl else fl
        d = 1 if c[i] > fu else -1 if c[i] < fl else d
        out[i] = d
    return out


def replay(job):
    sym, data, start, btc = job
    rows5, close5, out = data["5m"], [r[6] for r in data["5m"]], []
    c4t, c4 = [r[6] for r in data["4h"]], [r[4] for r in data["4h"]]
    e200_4 = ema(c4, 200)
    for tf in ("1h", "15m", "5m"):
        rows = data[tf]
        o, h, l, c = ([r[x] for r in rows] for x in (1, 2, 3, 4))
        cl, st = cloud(h, l), supertrend_series(h, l, c)
        busy = {}
        for i in range(82, len(rows)):  # the cloud exists from bar 78 on; bounces look 3 bars back
            now = rows[i][6]
            if rows[i][0] < start or not cl[i] or not cl[i - 1]:
                continue
            top, bot = cl[i]
            sigs = []
            if c[i] > top and c[i - 1] <= cl[i - 1][0]:  # first close above the cloud
                sigs.append(("breakout", 1))
            if c[i] < bot and c[i - 1] >= cl[i - 1][1]:  # first close below the cloud
                sigs.append(("breakout", -1))
            if all(c[x] > cl[x][0] for x in range(i - 3, i)) and l[i] <= top * 1.002 and c[i] > top and c[i] > o[i]:
                sigs.append(("bounce", 1))
            if all(c[x] < cl[x][1] for x in range(i - 3, i)) and h[i] >= bot * 0.998 and c[i] < bot and c[i] < o[i]:
                sigs.append(("bounce", -1))
            j = bisect.bisect_right(btc["t"], now) - 1
            if sigs:  # extras to pair the cloud with (no RSI): trend strength, volume, 4h trend
                strength = adx(h[i - 99:i + 1], l[i - 99:i + 1], c[i - 99:i + 1])
                vol = rows[i][5] / (sum(r[5] for r in rows[i - 20:i]) / 20 or 1)
                k4 = bisect.bisect_right(c4t, now) - 1
            for kind, s in sigs:
                b5 = bisect.bisect_right(close5, now) - 1
                for en, e in EXITS.items():
                    key = (tf, kind, s, en)
                    if now < busy.get(key, 0):
                        continue
                    ret, ct = research.settle(c[i], "LONG" if s > 0 else "SHORT", 0, rows5, b5, e)
                    if ret is not None:
                        busy[key] = ct
                        out.append({"tf": tf, "kind": kind, "exit": en, "st": st[i] == s, "r": ret,
                                    "btc": s * (btc["e50"][j] - btc["e200"][j]) > 0, "adx": strength,
                                    "vol": vol, "h4": k4 > 200 and s * (c4[k4] - e200_4[k4]) > 0})
    return out


def main():
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 90
    coins = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    ok = {s["symbol"] for s in get("/fapi/v1/exchangeInfo")["symbols"]
          if s["contractType"] == "PERPETUAL" and s["status"] == "TRADING" and s.get("underlyingType") == "COIN"
          and s["symbol"] not in ("PAXGUSDT", "XAUTUSDT")}
    tickers = [t for t in get("/fapi/v1/ticker/24hr") if t["symbol"] in ok and t["symbol"].endswith("USDT")
               and t["symbol"].isascii()]
    syms = [t["symbol"] for t in sorted(tickers, key=lambda t: -float(t["quoteVolume"]))[:coins]]
    end = int(time.time() * 1000)
    start = end - days * 86_400_000
    data = {s: candles(s, days, start, end) for s in syms}
    b1 = data["BTCUSDT"]["1h"]
    cc = [x[4] for x in b1]
    btc = {"t": [x[6] for x in b1], "e50": ema(cc, 50), "e200": ema(cc, 200)}
    with Pool(max(1, cpu_count() - 1)) as pool:
        rows = [r for part in pool.map(replay, [(s, data[s], start, btc) for s in syms]) for r in part]
    print(f"{days} days, {len(syms)} coins: Ichimoku cloud signals on their own and with non-RSI partners\n")
    partners = [("alone", lambda x: True), ("+Supertrend", lambda x: x["st"]), ("+BTC trend", lambda x: x["btc"]),
                ("+4H trend (EMA200)", lambda x: x["h4"]), ("+ADX>=25", lambda x: x["adx"] >= 25),
                ("+volume>=1.5x", lambda x: x["vol"] >= 1.5), ("+ST+BTC", lambda x: x["st"] and x["btc"]),
                ("+ST+4H+volume", lambda x: x["st"] and x["h4"] and x["vol"] >= 1.5),
                ("+ST+BTC+4H+ADX", lambda x: x["st"] and x["btc"] and x["h4"] and x["adx"] >= 25)]
    for tf in ("1h", "15m", "5m"):
        for kind in ("breakout", "bounce"):
            for en in EXITS:
                xs = [x for x in rows if x["tf"] == tf and x["kind"] == kind and x["exit"] == en]
                print(f"== {tf} {kind} {en}")
                for name, f in partners:
                    print(f"     {name:20} {stat([x for x in xs if f(x)])}")
        print()


if __name__ == "__main__":
    main()
