"""3m candles for the 3-minute Supertrend study (owner's request 2026-11-28): the top TOP USDT perpetuals by 24h
quote volume (crypto only) plus the coins the owner traded, the last DAYS days, saved as
history_cache/{sym}_3m.json = [[open ms, o, h, l, c, volume, taker buy volume], ...]. Reruns only add new candles.
Usage: python fetch_3m.py [DAYS=60] [TOP=100]"""
import json, os, sys, time

from backtest import get

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache")
OWNER = ["ROBOUSDT", "XMRUSDT", "TAUSDT", "ALLOUSDT", "BTCUSDT", "ELSAUSDT", "IOTAUSDT", "EVAAUSDT", "FOGOUSDT",
         "AKEUSDT", "4USDT", "AMDLUSDT", "NIOUSDT", "BIGTIMEUSDT", "GUAUSDT", "AIOTUSDT", "XRPUSDT"]
MS = 180_000


def coins(top):
    info = get("/fapi/v1/exchangeInfo")["symbols"]
    ok = {s["symbol"] for s in info if s["contractType"] == "PERPETUAL" and s["quoteAsset"] == "USDT"
          and s["status"] == "TRADING" and s.get("underlyingType") == "COIN" and s["symbol"] not in ("PAXGUSDT", "XAUTUSDT")}
    vols = sorted(((float(t["quoteVolume"]), t["symbol"]) for t in get("/fapi/v1/ticker/24hr") if t["symbol"] in ok),
                  reverse=True)
    return list(dict.fromkeys([s for _, s in vols[:top]] + [s for s in OWNER if s in ok]))


def one(sym, days, now):
    path = os.path.join(CACHE, f"{sym}_3m.json")
    rows = json.load(open(path)) if os.path.exists(path) else []
    start = rows[-1][0] + MS if rows else now - days * 86_400_000
    while start < now:
        batch = get(f"/fapi/v1/klines?symbol={sym}&interval=3m&startTime={start}&limit=1000")
        if not batch:
            break
        rows += [[r[0], float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[9])]
                 for r in batch if r[0] + MS <= now]
        start = batch[-1][0] + MS
        time.sleep(0.15)
    rows = [r for r in rows if r[0] >= now - days * 86_400_000]
    json.dump(rows, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    return len(rows)


if __name__ == "__main__":
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    top = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    now = int(time.time() * 1000)
    syms = coins(top)
    t0 = time.time()
    for i, s in enumerate(syms, 1):
        try:
            n = one(s, days, now)
        except Exception as e:
            print(f"{s}: {type(e).__name__} {e}", flush=True)
            continue
        if i % 20 == 0:
            print(f"{i}/{len(syms)} {s} {n} candles ({time.time() - t0:.0f}s)", flush=True)
    print(f"done {len(syms)} coins ({time.time() - t0:.0f}s)")
