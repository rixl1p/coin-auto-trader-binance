"""Volatile coins (15m ATR >= 0.6%, which the bot now skips): are there conditions under which they still pay?
Runs the bot's current rules with the calm filter off on cached candles (run research.py first).
Usage: python research_vol.py [DAYS=90] [COINS=200]"""
import bisect, sys, time
from multiprocessing import Pool, cpu_count

import research
import strategy
from backtest import FLAT_1M, TF, candles, get, stat
from indicators import atr, ema

EXITS = {"LIVE 15x: +1.5% / trend-break / -4% safety": ("trend", 1.5, 4.0, 24, None),
         "scalp: +1.5% / -2%": ("pct", 1.5, 2.0, 24, None)}


def replay(job):
    sym, data, start, btc = job
    strategy.CALM_MAX_ATR_PCT = 100  # calm filter off: record every coin, slice by volatility afterwards
    closes = {tf: [r[6] for r in data[tf]] for tf in TF}
    rows5, out = data["5m"], []
    c15 = [x[4] for x in data["15m"]]
    e50_15 = ema(c15, 50)
    a15s = research.wilder_atr([x[2] for x in data["15m"]], [x[3] for x in data["15m"]], c15)

    def brk(ct, s):
        if (ct + 1) % 900_000:
            return False
        j = bisect.bisect_right(closes["15m"], ct) - 1
        return j > 0 and e50_15[j] is not None and s * (c15[j] - (e50_15[j] - s * strategy.EXIT_ATR_ZONE * a15s[j])) < 0

    busy = {(e, sd): 0 for e in EXITS for sd in ("LONG", "SHORT")}
    for b, r in enumerate(rows5):
        now = r[6]
        if r[0] < start:
            continue
        k = {"1m": FLAT_1M}
        for tf, (_, n) in TF.items():
            i = bisect.bisect_right(closes[tf], now)
            if i < n - 1:
                break
            k[tf] = data[tf][i - (n - 1):i]
        else:
            feats = {}
            side, _ = strategy.signal(k, feats)
            if not side:
                continue
            sd = feats["side"]
            s = 1 if sd == "LONG" else -1
            j = bisect.bisect_right(btc["t"], now) - 1
            if s * (btc["e50"][j] - btc["e200"][j]) <= 0:
                continue  # the live bot also requires BTC's 1h trend on its side
            atr_pct = atr([x[2] for x in k["15m"]], [x[3] for x in k["15m"]], [x[4] for x in k["15m"]]) / r[4] * 100
            info = {"atr": atr_pct, "adx": feats["adx"], "vol": feats["vol5"], "chase": feats["chase"],
                    "rsi_min": feats["rsi_min"], "move24": feats["move24"]}
            for name, e in EXITS.items():
                if now < busy[(name, sd)]:
                    continue
                ret, ct = research.settle(r[4], sd, atr_pct, rows5, b, e, brk)
                if ret is not None:
                    busy[(name, sd)] = ct
                    out.append({**info, "exit": name, "r": ret})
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
    c = [x[4] for x in b1]
    btc = {"t": [x[6] for x in b1], "e50": ema(c, 50), "e200": ema(c, 200)}
    with Pool(max(1, cpu_count() - 1)) as pool:
        rows = [r for part in pool.map(replay, [(s, data[s], start, btc) for s in syms]) for r in part]
    print(f"{days} days, {len(syms)} coins, current rules + BTC trend, calm filter OFF\n")
    calm = lambda x: x["atr"] < 0.6
    vol = lambda x: x["atr"] >= 0.6
    slices = [
        ("calm coins (what the bot trades now)", calm),
        ("volatile coins, all", vol),
        ("volatile, ATR 0.6-1.2%", lambda x: vol(x) and x["atr"] < 1.2),
        ("volatile, ATR >= 1.2%", lambda x: x["atr"] >= 1.2),
        ("volatile + 1h ADX >= 30", lambda x: vol(x) and x["adx"] >= 30),
        ("volatile + 1h ADX >= 40", lambda x: vol(x) and x["adx"] >= 40),
        ("volatile + breakout volume >= 2x", lambda x: vol(x) and x["vol"] >= 2),
        ("volatile + breakout volume >= 3x", lambda x: vol(x) and x["vol"] >= 3),
        ("volatile + within 0.5% of the dip", lambda x: vol(x) and x["chase"] <= 0.5),
        ("volatile + deep RSI dip (<= 35)", lambda x: vol(x) and x["rsi_min"] <= 35),
        ("volatile + 24h move < 5%", lambda x: vol(x) and x["move24"] < 5),
        ("volatile + ADX >= 40 + volume >= 2x", lambda x: vol(x) and x["adx"] >= 40 and x["vol"] >= 2),
        ("volatile + ADX >= 30 + within 0.5% of dip", lambda x: vol(x) and x["adx"] >= 30 and x["chase"] <= 0.5),
        ("volatile + volume >= 2x + within 0.5% of dip", lambda x: vol(x) and x["vol"] >= 2 and x["chase"] <= 0.5),
    ]
    for en in EXITS:
        print(f"== {en}")
        xs = [x for x in rows if x["exit"] == en]
        for name, f in slices:
            print(f"  {name:46} {stat([x for x in xs if f(x)])}")
        print()


if __name__ == "__main__":
    main()
