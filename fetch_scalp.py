"""Owner 2026-12-05: "1m / 3m / 5m price-action scalping study". 1m candles for the last 9 months (3m / 5m are built
from them) -> history_cache/alt_<SYM>_1m.json (btc_5y_1m.json for BTC): BTC, the top N live USDT perpetual coins by
volume now, and every delisted one (those that died before the window return nothing). Usage: python fetch_scalp.py [N]"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import fetch_btc_5y as fb

YEARS = 0.75
fb.MS["3m"] = 180_000
get = lambda u: json.load(fb.urllib.request.urlopen(fb.urllib.request.Request(u, headers={"User-Agent": "coinbot"}), timeout=20))
info = [s for s in get("https://fapi.binance.com/fapi/v1/exchangeInfo")["symbols"]
        if s["contractType"] == "PERPETUAL" and s["quoteAsset"] == "USDT" and s.get("underlyingType") == "COIN"]
live = {s["symbol"] for s in info if s["status"] == "TRADING"}
vol = sorted((float(t["quoteVolume"]), t["symbol"]) for t in get("https://fapi.binance.com/fapi/v1/ticker/24hr")
             if t["symbol"] in live and t["symbol"] not in ("BTCUSDT", "USDCUSDT"))
dead = json.load(open(os.path.join(fb.OUT, "alt_delisted.json")))
syms = ["BTCUSDT"] + [s for s in [s for _, s in vol[::-1][:int(sys.argv[1]) if len(sys.argv) > 1 else 40]] + dead
                      if s.isascii()]
job = lambda sym: print(sym, *fb.fetch("1m", YEARS, sym), flush=True)
with ThreadPoolExecutor(3) as pool:  # ~3 calls/s x weight 10 stays under the 2400/min IP limit
    list(pool.map(job, syms))
