"""Volatile coins on longer candles: run the bot's rules with every timeframe shifted up one step
(trend 1D, structure 4H, pullback 1H, trigger 15M instead of 4H / 1H / 15M / 5M). Exits still play out on 5m
candles. Uses the cache from research.py plus daily candles. Usage: python research_tf.py [DAYS=90] [COINS=200]"""
import bisect, json, os, sys, time
from multiprocessing import Pool, cpu_count

import research
import strategy
from backtest import FLAT_1M, HERE, TF, candles, get, stat
from indicators import atr, ema

SHIFT = {"4h": "1d", "1h": "4h", "15m": "1h", "5m": "15m"}  # signal's slot -> candles fed into it
NEED = {slot: n for slot, (_, n) in TF.items()}
EXITS = {"trend-break + -4% safety, +1.5%": ("trend", 1.5, 4.0, 24, None),
         "trend-break + -4% safety, +3%": ("trend", 3.0, 4.0, 48, None),
         "+1.5% / -2%": ("pct", 1.5, 2.0, 24, None),
         "+3% / -3%": ("pct", 3.0, 3.0, 48, None)}


def daily(sym):
    path = os.path.join(HERE, "history_cache", f"{sym}_1d.json")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 12 * 3600:
        return json.load(open(path))
    rows = [[r[0], float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), r[6]]
            for r in get(f"/fapi/v1/klines?symbol={sym}&interval=1d&limit=500")]
    json.dump(rows, open(path, "w"))
    return rows


def replay(job):
    sym, data, d1, start, btc = job
    strategy.CALM_MAX_ATR_PCT = 100  # look at every coin; volatility is sliced afterwards on real 15m candles
    feed = {slot: (d1 if tf == "1d" else data[tf]) for slot, tf in SHIFT.items()}
    closes = {slot: [r[6] for r in rows] for slot, rows in feed.items()}
    rows5, close5, out = data["5m"], [r[6] for r in data["5m"]], []
    real15 = data["15m"]
    close15 = [r[6] for r in real15]
    pull = feed["15m"]  # the pullback slot (1h candles here) also drives the trend-break exit
    cp = [x[4] for x in pull]
    e50p, ap = ema(cp, 50), research.wilder_atr([x[2] for x in pull], [x[3] for x in pull], cp)

    def brk(ct, s):
        j = bisect.bisect_right(closes["15m"], ct) - 1
        if j < 1 or closes["15m"][j] != ct or e50p[j] is None:
            return False  # only right when a pullback-slot candle closes
        return s * (cp[j] - (e50p[j] - s * strategy.EXIT_ATR_ZONE * ap[j])) < 0

    busy = {(e, sd): 0 for e in EXITS for sd in ("LONG", "SHORT")}
    for r in feed["5m"]:  # step on each closed trigger candle (15m)
        now = r[6]
        if r[0] < start:
            continue
        k = {"1m": FLAT_1M}
        for slot, n in NEED.items():
            i = bisect.bisect_right(closes[slot], now)
            if i < n - 1:
                break
            k[slot] = feed[slot][i - (n - 1):i]
        else:
            feats = {}
            side, _ = strategy.signal(k, feats)
            if not side:
                continue
            sd = feats["side"]
            s = 1 if sd == "LONG" else -1
            j = bisect.bisect_right(btc["t"], now) - 1
            if s * (btc["e50"][j] - btc["e200"][j]) <= 0:
                continue  # BTC 1h trend on our side, like the live bot
            q = bisect.bisect_right(close15, now)
            w = real15[max(0, q - 99):q]
            atr_pct = atr([x[2] for x in w], [x[3] for x in w], [x[4] for x in w]) / r[4] * 100
            b5 = bisect.bisect_right(close5, now) - 1
            for name, e in EXITS.items():
                if now < busy[(name, sd)]:
                    continue
                ret, ct = research.settle(r[4], sd, atr_pct, rows5, b5, e, brk)
                if ret is not None:
                    busy[(name, sd)] = ct
                    out.append({"atr": atr_pct, "adx": feats["adx"], "exit": name, "r": ret})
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
    jobs = []
    for s in syms:
        d1 = daily(s)
        time.sleep(0.1)
        if len(d1) >= NEED["4h"] + 10:  # needs ~300 daily candles of history
            jobs.append((s, candles(s, days, start, end), d1, start))
    b1 = candles("BTCUSDT", days, start, end)["1h"]
    c = [x[4] for x in b1]
    btc = {"t": [x[6] for x in b1], "e50": ema(c, 50), "e200": ema(c, 200)}
    with Pool(max(1, cpu_count() - 1)) as pool:
        rows = [r for part in pool.map(replay, [j + (btc,) for j in jobs]) for r in part]
    print(f"{days} days, {len(jobs)} coins with 300+ days of history, timeframes shifted up "
          f"(1D trend, 4H structure, 1H pullback, 15M trigger), BTC trend on our side\n")
    for en in EXITS:
        xs = [x for x in rows if x["exit"] == en]
        print(f"{en:34} calm {stat([x for x in xs if x['atr'] < 0.6]):27} volatile "
              f"{stat([x for x in xs if x['atr'] >= 0.6]):27} very volatile (>=1.2%) "
              f"{stat([x for x in xs if x['atr'] >= 1.2])}")


if __name__ == "__main__":
    main()
