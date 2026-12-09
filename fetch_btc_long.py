"""Long BTC history for research_btc_top.py (owner 2026-11-30: BTC up-then-down turns). Public endpoints, no key:
Binance futures BTCUSDT / ETHUSDT 1h klines (with taker-buy volume), BTCUSDT premium index 1h, funding history,
Coinbase BTC-USD 1h (for the Coinbase premium), alternative.me Fear & Greed (daily). From 2020-01-01.
Writes history_cache/btc_long.json. Usage: python fetch_btc_long.py"""
import json, os, time, urllib.request
from datetime import datetime, timezone

START, H = 1577836800000, 3_600_000
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache", "btc_long.json")


def get(url):
    for k in range(5):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research"}), timeout=20))
        except Exception:
            time.sleep(2 + 3 * k)
    raise RuntimeError(url)


def binance(path, sym, key="interval=1h&"):
    rows, t = [], START
    while True:
        part = get(f"https://fapi.binance.com{path}?symbol={sym}&{key}limit=1000&startTime={t}")
        if not part:
            return rows
        rows += part
        t = int(part[-1][0] if isinstance(part[-1], list) else part[-1]["fundingTime"]) + 1
        if len(part) < 1000:
            return rows
        time.sleep(0.2)


def coinbase():
    rows, t, now = {}, START // 1000, int(time.time())
    while t < now:
        iso = lambda s: datetime.fromtimestamp(s, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for r in get(f"https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=3600&start={iso(t)}&end={iso(t + 299 * 3600)}"):
            rows[r[0] * 1000] = r[4]  # close
        t += 300 * 3600
        time.sleep(0.15)
    return sorted(rows.items())


if __name__ == "__main__":
    d = {"btc": binance("/fapi/v1/klines", "BTCUSDT"), "eth": binance("/fapi/v1/klines", "ETHUSDT"),
         "premium": binance("/fapi/v1/premiumIndexKlines", "BTCUSDT"),
         "funding": [(int(r["fundingTime"]), float(r["fundingRate"])) for r in binance("/fapi/v1/fundingRate", "BTCUSDT", "")],
         "coinbase": coinbase(),
         "fng": [(int(r["timestamp"]) * 1000, int(r["value"])) for r in get("https://api.alternative.me/fng/?limit=0")["data"]]}
    json.dump(d, open(OUT, "w"))
    print({k: len(v) for k, v in d.items()})
