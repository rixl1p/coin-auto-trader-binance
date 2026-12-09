"""Funding rate history (every 8h, some coins 4h / 1h) for every coin that has 1h candles in history_cache
(fetch_alts.py) -> history_cache/fund_<SYM>.json: [[funding time ms, rate], ...]. Public endpoint, no key.
Binance shares 500 calls / 5 min / IP for this endpoint: 3 threads x (~3s reply + 0.65s pause) stays under it. Resumes from the last saved row.
Usage: python fetch_funding.py"""
import glob
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import fetch_btc_5y as fb


def fetch(sym):
    path = os.path.join(fb.OUT, f"fund_{sym}.json")
    rows = json.load(open(path)) if os.path.exists(path) else []
    start = rows[-1][0] + 1 if rows else int(time.time() * 1000) - 5 * 365 * 86_400_000
    while True:
        url = f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={sym}&startTime={start}&limit=1000"
        for attempt in range(5):
            try:
                part = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "coinbot"}), timeout=20))
                break
            except OSError:
                time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(url)
        time.sleep(0.65)
        if not part:
            break
        rows += [[int(r["fundingTime"]), float(r["fundingRate"])] for r in part]
        start = rows[-1][0] + 1
        if len(part) < 1000:
            break
    with open(path + ".tmp", "w") as fh:
        json.dump(rows, fh, separators=(",", ":"))
    os.replace(path + ".tmp", path)
    return len(rows)


if __name__ == "__main__":
    syms = ["BTCUSDT"] + sorted(os.path.basename(f)[4:-8] for f in glob.glob(os.path.join(fb.OUT, "alt_*_1h.json")))
    with ThreadPoolExecutor(3) as pool:
        for s, n in zip(syms, pool.map(fetch, syms)):
            print(s, n, flush=True)
