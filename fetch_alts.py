"""Owner 2026-12-05: long history of alts to study how they follow BTC. 1h candles for 5 years ->
history_cache/alt_<SYM>_1h.json (format as fetch_btc_5y.py): the top N USDT perpetual coins by 24h volume now
(no stock tokens) plus every delisted one still served, so coins that died are in the study too (survivor bias).
Usage: python fetch_alts.py [N]"""
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import fetch_btc_5y as fb

get = lambda u: json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "coinbot"}), timeout=20))
info = [s for s in get("https://fapi.binance.com/fapi/v1/exchangeInfo")["symbols"]
        if s["contractType"] == "PERPETUAL" and s["quoteAsset"] == "USDT" and s.get("underlyingType") == "COIN"]
live = {s["symbol"] for s in info if s["status"] == "TRADING"}
vol = sorted((float(t["quoteVolume"]), t["symbol"]) for t in get("https://fapi.binance.com/fapi/v1/ticker/24hr")
             if t["symbol"] in live and t["symbol"] not in ("BTCUSDT", "USDCUSDT"))
syms = [s for _, s in vol[::-1][:int(sys.argv[1]) if len(sys.argv) > 1 else 60]]
dead = [s["symbol"] for s in info if s["status"] == "SETTLING"]
json.dump(dead, open(fb.os.path.join(fb.OUT, "alt_delisted.json"), "w"))
syms = [s for s in syms + dead if s.isascii()]  # a few coins have Chinese names the URL cannot carry
job = lambda sym: print(sym, *fb.fetch("1h", 5, sym), flush=True)
with ThreadPoolExecutor(3) as pool:  # ~3 calls/s x weight 10 stays under the 2400/min IP limit
    list(pool.map(job, syms))
