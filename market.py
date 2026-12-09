"""Market data for the scalping engine (paper.py): candles with taker-buy volume (for CVD), session VWAP,
spreads, order book imbalance, open interest, funding and the tradable coin universe. REST only, using bot.api
(signing, errors); the live bot is untouched. Every candle list returned here holds CLOSED candles only."""
import time

import bot

# Binance kline row: 0 open time, 1 open, 2 high, 3 low, 4 close, 5 volume, 6 close time, 7 quote volume,
# 8 trades, 9 taker buy base, 10 taker buy quote
MAX_SPREAD_PCT = 0.06        # skip coins whose best bid/ask spread is wider than this
MIN_QUOTE_VOLUME = 20e6      # 24h USDT volume floor
MIN_LISTED_DAYS = 14         # skip freshly listed coins (thin history, wild moves)
ABNORMAL_24H_PCT = 25        # |24h change| above this: classified abnormal, not traded


def candles(sym, tf, limit):
    """Closed candles as float lists: dict o, h, l, c, v, qv (quote volume), tbq (taker buy quote), t (close time)."""
    rows = bot.api("GET", "/fapi/v1/klines", {"symbol": sym, "interval": tf, "limit": limit + 1})
    now = time.time() * 1000
    rows = [r for r in rows if r[6] < now][-limit:]  # drop the forming candle
    return {"o": [float(r[1]) for r in rows], "h": [float(r[2]) for r in rows], "l": [float(r[3]) for r in rows],
            "c": [float(r[4]) for r in rows], "v": [float(r[5]) for r in rows], "qv": [float(r[7]) for r in rows],
            "tbq": [float(r[10]) for r in rows], "t": [r[6] for r in rows]}


def cvd(k):
    """Cumulative volume delta from candles: aggressive buys minus aggressive sells, in quote currency."""
    out, total = [], 0.0
    for qv, tbq in zip(k["qv"], k["tbq"]):
        total += 2 * tbq - qv  # taker buys - taker sells = tbq - (qv - tbq)
        out.append(total)
    return out


def vwap(k):
    """Session VWAP (resets at 00:00 UTC) for every candle."""
    out, pv, vv, day = [], 0.0, 0.0, None
    for h, l, c, v, t in zip(k["h"], k["l"], k["c"], k["v"], k["t"]):
        if t // 86_400_000 != day:
            day, pv, vv = t // 86_400_000, 0.0, 0.0
        pv, vv = pv + (h + l + c) / 3 * v, vv + v
        out.append(pv / vv if vv else c)
    return out


def spreads():
    """{symbol: spread % of mid} for every futures symbol, one request."""
    out = {}
    for b in bot.api("GET", "/fapi/v1/ticker/bookTicker"):
        bid, ask = float(b["bidPrice"]), float(b["askPrice"])
        if bid > 0 and ask > 0:
            out[b["symbol"]] = (ask - bid) / ((ask + bid) / 2) * 100
    return out


def walk_book(levels, qty, s, limit=None):
    """Fill qty against book levels [[price, qty], ...] best first (asks for a buy s=1, bids for a sell s=-1), only at
    prices no worse than limit when given -> (filled qty, average price). A market order's expected fill, or with
    limit an IOC limit order's."""
    got = cost = 0.0
    for p, q in levels:
        p, q = float(p), float(q)
        if got >= qty or (limit is not None and s * (p - limit) > 0):
            break
        take = min(q, qty - got)
        got, cost = got + take, cost + take * p
    return got, (cost / got if got else 0.0)


def ask_share(sym, levels=10):
    """Share of the top-levels order book value on the ask (selling) side right now, one snapshot."""
    d = bot.api("GET", "/fapi/v1/depth", {"symbol": sym, "limit": levels})
    b, a = (sum(float(p) * float(q) for p, q in d[side]) for side in ("bids", "asks"))
    return round(a / (a + b), 3) if a + b else None


def order_book_imbalance(sym, levels=10, wait=1.5):
    """OBI over the top levels, (bid - ask) / (bid + ask) in quote value. Two snapshots `wait` seconds apart and the
    smaller value per side, so orders placed and pulled in between (spoofing) do not count."""
    sides = []
    for n in range(2):
        d = bot.api("GET", "/fapi/v1/depth", {"symbol": sym, "limit": levels})
        sides.append((sum(float(p) * float(q) for p, q in d["bids"][:levels]),
                      sum(float(p) * float(q) for p, q in d["asks"][:levels])))
        if n == 0:
            time.sleep(wait)
    bid, ask = min(sides[0][0], sides[1][0]), min(sides[0][1], sides[1][1])
    return (bid - ask) / (bid + ask) if bid + ask else 0.0


def oi_change(sym):
    """Open interest % change over the last hour (5m history), or None when unavailable."""
    try:
        rows = bot.api("GET", "/futures/data/openInterestHist", {"symbol": sym, "period": "5m", "limit": 13})
        a, b = float(rows[0]["sumOpenInterest"]), float(rows[-1]["sumOpenInterest"])
        return (b / a - 1) * 100 if a else None
    except Exception:
        return None


def funding_rates():
    """{symbol: last funding rate %}."""
    return {p["symbol"]: float(p["lastFundingRate"]) * 100 for p in bot.api("GET", "/fapi/v1/premiumIndex")}


def universe(btc_atr_pct):
    """Coins to scan: crypto USDT perpetuals by 24h quote volume, size 30-100 by market mood (busy BTC -> fewer,
    most liquid coins; quiet BTC -> more coins), minus wide spreads, thin volume, fresh listings and abnormal
    movers (returned separately)."""
    n = 30 if btc_atr_pct >= 1.2 else 80 if btc_atr_pct < 0.5 else 50
    info = bot.api("GET", "/fapi/v1/exchangeInfo")["symbols"]
    listed = {s["symbol"]: s.get("onboardDate", 0) for s in info}
    rules = bot.symbol_rules()  # crypto-only USDT perpetuals that are trading (bot's own filter)
    spread = spreads()
    tickers = sorted((t for t in bot.api("GET", "/fapi/v1/ticker/24hr") if t["symbol"] in rules
                      and t["symbol"].isascii()), key=lambda t: -float(t["quoteVolume"]))
    picked, abnormal, now = [], [], time.time() * 1000
    for t in tickers:
        s = t["symbol"]
        if (float(t["quoteVolume"]) < MIN_QUOTE_VOLUME or spread.get(s, 99) > MAX_SPREAD_PCT
                or now - listed.get(s, 0) < MIN_LISTED_DAYS * 86_400_000):
            continue
        if abs(float(t["priceChangePercent"])) > ABNORMAL_24H_PCT:
            abnormal.append(s)
            continue
        picked.append(s)
        if len(picked) >= n:
            break
    return picked, abnormal, spread
