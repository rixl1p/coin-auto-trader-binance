"""Learn from past charts: replay the bot's entry rules over the last DAYS of Binance futures candles for the COINS
highest-volume crypto coins, paper-trading every setup like the live learner.
Usage:
  python backtest.py [DAYS=90] [COINS=40]        -> history.json + the /learn style report (current rules)
  python backtest.py [DAYS] [COINS] grid         -> compares RSI settings x stop/take/hold settings
Candles are cached in history_cache/ for 12 hours, so a second run skips the download.
Not replayed: the 1-minute spike guard (needs 1m data), news / US market-hours blocks, the coin-list rotation,
break-even and early exits. A candle touching both stop and target counts as a loss."""
import bisect, json, os, sys, time
from multiprocessing import Pool, cpu_count
from statistics import mean
from urllib.request import urlopen

import learn
import strategy

BASE = "https://fapi.binance.com"
HERE = os.path.dirname(os.path.abspath(__file__))
TF = {"4h": (14_400_000, 300), "1h": (3_600_000, 300), "15m": (900_000, 100), "5m": (300_000, 60)}
FLAT_1M = [[0, 1.0, 1.0, 1.0, 1.0, 0.0]] * 15  # stands in for 1m data: never trips the spike guard
NOW_RULES = {"RSI_DIP": strategy.RSI_DIP, "RSI_MAX_NOW": strategy.RSI_MAX_NOW}
NOW_EXIT = (learn.TP, learn.SL, learn.MAX_HOURS)
GRID_RULES = {"RSI 45/60 (now)": NOW_RULES, "RSI 50/65 (looser)": {"RSI_DIP": 50, "RSI_MAX_NOW": 65}}
GRID_EXITS = [NOW_EXIT, (1.0, 1.5, 12), (1.0, 1.0, 4), (0.8, 1.0, 2), (0.6, 0.8, 1), (0.5, 0.5, 1)]


def get(path):
    for attempt in range(4):  # a long download hits the odd network timeout; retry instead of losing the run
        try:
            return json.load(urlopen(BASE + path, timeout=30))
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def fetch(sym, tf, start, end):
    rows, ms = [], TF[tf][0]
    while start < end:
        batch = get(f"/fapi/v1/klines?symbol={sym}&interval={tf}&startTime={start}&limit=1000")
        if not batch:
            break
        rows += [[r[0], float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), r[6]] for r in batch]
        start = batch[-1][0] + ms
        time.sleep(0.15)  # ~2000 request weight per minute, under Binance's 2400 limit
    return rows


def candles(sym, days, start, end):
    path = os.path.join(HERE, "history_cache", f"{sym}_{days}d.json")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 12 * 3600:
        return json.load(open(path))
    data = {tf: fetch(sym, tf, start - (cnt + 2) * ms, end) for tf, (ms, cnt) in TF.items()}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(data, open(path, "w"))
    return data


def replay(job):
    """One coin: step through every closed 5m candle; for each rule set record each setup and settle it with each
    exit setting on the candles after it (one paper trade per side and setting at a time)."""
    sym, data, start, rank, rule_sets, exits = job
    closes = {tf: [r[6] for r in data[tf]] for tf in TF}
    rows5, out = data["5m"], []
    for rname, overrides in rule_sets.items():
        for key, val in overrides.items():
            setattr(strategy, key, val)  # this runs in a worker process, so the change stays local
        busy = {(e, side): 0 for e in exits for side in ("LONG", "SHORT")}
        for b, r in enumerate(rows5):
            now = r[6]
            if r[0] < start:
                continue
            k = {"1m": FLAT_1M}
            for tf, (_, n) in TF.items():
                i = bisect.bisect_right(closes[tf], now)  # candles already closed at this moment
                if i < n - 1:
                    break
                k[tf] = data[tf][i - (n - 1):i]
            else:
                feats = {}
                side, _ = strategy.signal(k, feats)
                if not feats:
                    continue
                for e in exits:
                    if now < busy[(e, feats["side"])]:
                        continue
                    rec = {"sym": sym, "rank": rank, "rules": rname, "exit": e, "t": now + 1, "px": r[4],
                           "passed": bool(side), **feats, "res": None, "r": None}
                    for q in range(b + 1, len(rows5)):
                        res = learn.resolve(rec, [rows5[q]], *e)
                        if res:
                            rec["res"], rec["r"] = res
                            busy[(e, feats["side"])] = rows5[q][6]
                            out.append(rec)
                            break
    return out


def stat(xs):
    if not xs:
        return f"{'0':>5}건"
    return f"{len(xs):5}건 승률 {sum(x['r'] > 0 for x in xs) / len(xs):4.0%} 평균 {mean(x['r'] for x in xs):+.3f}%"


def main():
    args = [a for a in sys.argv[1:] if a != "grid"]
    grid = "grid" in sys.argv
    days = int(args[0]) if args else 90
    coins = int(args[1]) if len(args) > 1 else 40
    # crypto perpetuals only, like the bot: gold, silver, oil and stock contracts are TRADIFI_PERPETUAL
    coins_ok = {s["symbol"] for s in get("/fapi/v1/exchangeInfo")["symbols"]
                if s["contractType"] == "PERPETUAL" and s["status"] == "TRADING" and s.get("underlyingType") == "COIN"
                and s["symbol"] not in ("PAXGUSDT", "XAUTUSDT")}  # gold-backed tokens, same as the bot
    tickers = [t for t in get("/fapi/v1/ticker/24hr")
               if t["symbol"] in coins_ok and t["symbol"].endswith("USDT") and t["symbol"].isascii()]
    syms = [t["symbol"] for t in sorted(tickers, key=lambda t: -float(t["quoteVolume"]))[:coins]]
    end = int(time.time() * 1000)
    start = end - days * 86_400_000
    rule_sets, exits = (GRID_RULES, GRID_EXITS) if grid else ({"now": NOW_RULES}, [NOW_EXIT])
    jobs = []
    for n, sym in enumerate(syms, 1):
        print(f"[{n}/{len(syms)}] candles {sym}", flush=True)
        jobs.append((sym, candles(sym, days, start, end), start, n, rule_sets, exits))
    print("replaying...", flush=True)
    with Pool(max(1, cpu_count() - 1)) as pool:
        rows = [r for part in pool.map(replay, jobs) for r in part]
    print(f"\n{days} days, {len(syms)} coins: {', '.join(syms)}\n")
    if not grid:
        json.dump(rows, open(os.path.join(HERE, "history.json"), "w"))
        print(learn.report(rows))
        return
    half = coins // 2
    print(f"{'rules':20} {'take/stop/max hold':20} {'all setups':28} {'bot passes':28} "
          f"{'bot passes, top ' + str(half):30} {'bot passes, rank ' + str(half + 1) + '+'}")
    for rname in rule_sets:
        for e in exits:
            xs = [r for r in rows if r["rules"] == rname and r["exit"] == e]
            p = [r for r in xs if r["passed"]]
            print(f"{rname:20} {f'+{e[0]}% / -{e[1]}% / {e[2]}h':20} {stat(xs):28} {stat(p):28} "
                  f"{stat([r for r in p if r['rank'] <= half]):30} {stat([r for r in p if r['rank'] > half])}")


if __name__ == "__main__":
    main()
