"""Research on cached past candles (run backtest.py first): fast exits, ATR-scaled exits, looser timing, and filters
the bot does not use yet (BTC direction, hour of day, coin volatility).
Usage: python research.py [DAYS=90] [COINS=80]"""
import bisect, sys, time
from multiprocessing import Pool, cpu_count
from statistics import mean

import strategy
from backtest import FLAT_1M, TF, candles, get, stat
from indicators import atr, ema

FEE = 0.1
# name: (kind, take, stop, max hours, fast exit (5m bars, min gain %) or None); kind "pct" = price %, "atr" = x 15m ATR
EXITS = {
    "LIVE: +1.5% / trend-break / -4% safety": ("trend", 1.5, 4.0, 24, None),
    "LIVE at 30x: ... / -2% safety": ("trend", 1.5, 2.0, 24, None),
    "scalp: +1.5% / -2%, up to 24h": ("pct", 1.5, 2.0, 24, None),
    "hold: +1.5% / -6%, up to 72h": ("pct", 1.5, 6.0, 72, None),
    "hold: +1.5% / -4%, up to 48h": ("pct", 1.5, 4.0, 48, None),
}
_UNUSED_EXITS = {
    "now: +1.5% / -2%": ("pct", 1.5, 2.0, 24, None),
    "+1% / -1%, 4h": ("pct", 1.0, 1.0, 4, None),
    "now + out if not up after 15m": ("pct", 1.5, 2.0, 24, (3, 0.0)),
    "now + out if not up after 30m": ("pct", 1.5, 2.0, 24, (6, 0.0)),
    "ATR x1.0 / x1.0, 4h": ("atr", 1.0, 1.0, 4, None),
    "ATR x1.5 / x1.0, 6h": ("atr", 1.5, 1.0, 6, None),
    "ATR x0.8 / x1.2, 4h": ("atr", 0.8, 1.2, 4, None),
    "ATR x1.0 / x1.0 + out if not up after 30m": ("atr", 1.0, 1.0, 4, (6, 0.0)),
    # "hold on": a far stop, so sideways noise does not stop us out while the trend holds; only a real break does
    "hold: +1.5% / -4%, up to 48h": ("pct", 1.5, 4.0, 48, None),
    "hold: +1.5% / -6%, up to 72h": ("pct", 1.5, 6.0, 72, None),
    "hold: ATR x1.5 / x4, up to 48h": ("atr", 1.5, 4.0, 48, None),
}
RULES = {
    "now": {"RSI_DIP": strategy.RSI_DIP, "RSI_MAX_NOW": strategy.RSI_MAX_NOW},
}
_UNUSED_RULES = {
    "RSI 50/65": {"RSI_DIP": 50, "RSI_MAX_NOW": 65},
    "no RSI/MFI timing": {"RSI_DIP": 100, "RSI_MAX_NOW": 100},  # setup + 5m breakout + volume only
}


def settle(px, side, atr_pct, rows, b, e, brk=None):
    """Paper trade from candle b on -> (price % after fees, close time). Stop wins ties inside one candle.
    kind "trend" also closes at a 5m close when brk(close_time, s) says a 15m candle just closed through the zone."""
    kind, tp, sl, hours, fast = e
    if kind == "atr":
        tp, sl = tp * atr_pct, sl * atr_pct
    s = 1 if side == "LONG" else -1
    win_px, loss_px, t0 = px * (1 + s * tp / 100), px * (1 - s * sl / 100), rows[b][6]
    for q in range(b + 1, len(rows)):
        _, _, hi, lo, cl, _, ct = rows[q]
        if s * ((lo if s > 0 else hi) - loss_px) <= 0:
            return -sl - FEE, ct
        if s * ((hi if s > 0 else lo) - win_px) >= 0:
            return tp - FEE, ct
        gain = s * (cl / px - 1) * 100
        if (fast and q - b == fast[0] and gain <= fast[1]) or ct >= t0 + hours * 3600_000:
            return gain - FEE, ct
        if kind == "trend" and brk(ct, s):
            return gain - FEE, ct
    return None, None


def wilder_atr(h, l, c, n=14):
    out, a = [None] * len(c), None
    for i in range(1, len(c)):
        tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        a = tr if a is None else (a * (n - 1) + tr) / n
        out[i] = a
    return out


def replay(job):
    sym, data, start, rank, btc = job
    closes = {tf: [r[6] for r in data[tf]] for tf in TF}
    rows5, out = data["5m"], []
    c15 = [x[4] for x in data["15m"]]
    e50_15, a15s = ema(c15, 50), wilder_atr([x[2] for x in data["15m"]], [x[3] for x in data["15m"]], c15)

    def brk(ct, s):  # the bot's trend-break exit: a 15m close beyond EMA50 -+ EXIT_ATR_ZONE x ATR
        if (ct + 1) % 900_000:
            return False
        j = bisect.bisect_right(closes["15m"], ct) - 1
        return j > 0 and e50_15[j] is not None and s * (c15[j] - (e50_15[j] - s * strategy.EXIT_ATR_ZONE * a15s[j])) < 0
    for rname, overrides in RULES.items():
        for key, val in overrides.items():
            setattr(strategy, key, val)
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
                    continue  # research looks at trades the bot would actually take
                sd = feats["side"]
                s = 1 if sd == "LONG" else -1
                h15 = [x[2] for x in k["15m"]], [x[3] for x in k["15m"]], [x[4] for x in k["15m"]]
                atr_pct = atr(*h15) / h15[2][-1] * 100
                j = bisect.bisect_right(btc["t"], now) - 1  # BTC 1h candle closed by now
                c4 = [x[4] for x in k["4h"]]
                info = {"sym": sym, "rank": rank, "rules": rname, "atr_pct": atr_pct,
                        "h4_ema20_with": s * (c4[-1] - ema(c4, 20)[-1]) > 0,
                        "btc_trend_with": s * (btc["e50"][j] - btc["e200"][j]) > 0,
                        "btc_4h_with": s * (btc["c"][j] / btc["c"][j - 4] - 1) * 100,
                        "hour": time.gmtime(now / 1000).tm_hour}
                for name, e in EXITS.items():
                    if now < busy[(name, sd)]:
                        continue
                    ret, ct = settle(r[4], sd, atr_pct, rows5, b, e, brk)
                    if ret is None:
                        continue
                    busy[(name, sd)] = ct
                    out.append({**info, "exit": name, "r": ret})
    return out


def main():
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 90
    coins = int(sys.argv[2]) if len(sys.argv) > 2 else 80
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
    btc = {"t": [x[6] for x in b1], "c": c, "e50": ema(c, 50), "e200": ema(c, 200)}
    with Pool(max(1, cpu_count() - 1)) as pool:
        rows = [r for part in pool.map(replay, [(s, data[s], start, n, btc) for n, s in enumerate(syms, 1)])
                for r in part]
    print(f"{days} days, {len(syms)} crypto coins, trades the bot would take (all checks passed)\n")
    print(f"{'timing rules':22} {'exit':44} {'result'}")
    for rn in RULES:
        for en in EXITS:
            print(f"{rn:22} {en:44} {stat([x for x in rows if x['rules'] == rn and x['exit'] == en])}")
    print("\n== 4H short-term trend (4H close vs 4H EMA20), on top of the current rules + BTC 1h trend same way")
    for en in EXITS:
        xs = [x for x in rows if x["exit"] == en and x["btc_trend_with"]]
        print(f"  {en:32} all {stat(xs):27} 4H EMA20 with us {stat([x for x in xs if x['h4_ema20_with']]):27} "
              f"against {stat([x for x in xs if not x['h4_ema20_with']])}")
    sys.exit()
    calm = lambda x: x["atr_pct"] < 0.6
    euro = lambda x: 8 <= x["hour"] < 16
    btc = lambda x: x["btc_trend_with"]
    print("\n== combined filters (calm coin = 15m ATR < 0.6%, Europe/US hours = UTC 08-16, BTC 1h trend same way)")
    for rn in RULES:
        for en in ("now: +1.5% / -2%", "hold: +1.5% / -4%, up to 48h", "hold: +1.5% / -6%, up to 72h",
                   "hold: ATR x1.5 / x4, up to 48h", "now + out if not up after 30m"):
            xs = [x for x in rows if x["rules"] == rn and x["exit"] == en]
            print(f"{rn:18} {en:32} calm {stat([x for x in xs if calm(x)]):27} calm+BTC "
                  f"{stat([x for x in xs if calm(x) and btc(x)]):27} calm+BTC+hours "
                  f"{stat([x for x in xs if calm(x) and btc(x) and euro(x)]):27} BTC+hours "
                  f"{stat([x for x in xs if btc(x) and euro(x)])}")
    for rn in ():  # pooled slices printed by the first run; skipped now
        base = [x for x in rows if x["rules"] == rn]
        print(f"\n== slices, timing '{rn}' (every exit setting pooled, so compare rows, not totals)")
        for name, f in (("BTC 1h trend same way", lambda x: x["btc_trend_with"]),
                        ("BTC 1h trend opposite", lambda x: not x["btc_trend_with"]),
                        ("BTC last 4h moved our way > +0.5%", lambda x: x["btc_4h_with"] > 0.5),
                        ("BTC last 4h flat (+-0.5%)", lambda x: abs(x["btc_4h_with"]) <= 0.5),
                        ("BTC last 4h moved against < -0.5%", lambda x: x["btc_4h_with"] < -0.5),
                        ("coin 15m ATR < 0.6%", lambda x: x["atr_pct"] < 0.6),
                        ("coin 15m ATR 0.6-1.2%", lambda x: 0.6 <= x["atr_pct"] < 1.2),
                        ("coin 15m ATR >= 1.2%", lambda x: x["atr_pct"] >= 1.2),
                        ("UTC 00-08 (KST 09-17)", lambda x: x["hour"] < 8),
                        ("UTC 08-16 (KST 17-01)", lambda x: 8 <= x["hour"] < 16),
                        ("UTC 16-24 (KST 01-09)", lambda x: x["hour"] >= 16),
                        ("top 40 by volume", lambda x: x["rank"] <= 40),
                        ("rank 41-80", lambda x: x["rank"] > 40)):
            print(f"  {name:40} {stat([x for x in base if f(x)])}")


if __name__ == "__main__":
    main()
