"""BTCUSDT futures candles for the last 5 years (owner 2026-12-05), public Binance endpoint, no key.
Writes history_cache/btc_5y_<tf>.json: [[open ms, o, h, l, c, volume, taker buy volume], ...], closed candles only.
Run again to extend: it continues from the last saved candle. Usage: python fetch_btc_5y.py [tf ...]"""
import json
import os
import sys
import time
import urllib.request

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache")
MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}


def fetch(tf, years=5, sym="BTCUSDT"):
    path = os.path.join(OUT, f"btc_5y_{tf}.json" if sym == "BTCUSDT" else f"alt_{sym}_{tf}.json")
    rows = json.load(open(path)) if os.path.exists(path) else []
    now = int(time.time() * 1000)
    start = rows[-1][0] + MS[tf] if rows else now - int(years * 365 * 86_400_000)
    while start < now - MS[tf]:
        url = f"https://fapi.binance.com/fapi/v1/klines?symbol={sym}&interval={tf}&startTime={start}&limit=1500"
        for attempt in range(5):
            try:
                part = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "coinbot"}), timeout=20))
                break
            except OSError:
                time.sleep(3 * (attempt + 1))
        else:
            raise RuntimeError(url)
        part = [r for r in part if int(r[6]) < now]
        if not part:
            if not rows:  # not listed yet at start: jump ahead a month
                start += 30 * 86_400_000
                continue
            break
        rows += [[int(r[0])] + [float(x) for x in r[1:6]] + [float(r[9])] for r in part]
        start = int(part[-1][0]) + MS[tf]
        time.sleep(0.3)  # weight 10 per call: stays far under the IP limit the bot shares
    with open(path + ".tmp", "w") as fh:
        json.dump(rows, fh, separators=(",", ":"))
    os.replace(path + ".tmp", path)
    if not rows:
        return 0, "-", "-"
    return len(rows), time.strftime("%Y-%m-%d", time.gmtime(rows[0][0] / 1000)), time.strftime("%Y-%m-%d %H:%M", time.gmtime(rows[-1][0] / 1000))


if __name__ == "__main__":
    for tf in sys.argv[1:] or ["1d", "4h", "1h", "15m", "5m"]:
        print(tf, *fetch(tf), flush=True)
