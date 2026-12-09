"""4h Ichimoku cloud + Bollinger + ADX + ATR entries (owner's idea 2026-11-28). research_cloud.py tested 288 settings
on 5m / 15m / 1h / 4h; only 4h made money in both periods. This one (one position, price %, 0.14% cost):
recent 90 days 0.5 trades/day, 43% win, +36.8%, PF 1.37, MDD 20% | older 103 days 0.4/day, 42% win, +26.1%, PF 1.33.
Long (short mirrored), on the last closed 4h candle:
- close above the cloud (span A / B displaced 26) and the cloud green (A > B)
- the close breaks the upper Bollinger band (20, 2) for the first time
- band squeeze in the last 6 candles (width in the lowest 20% of the last 61), ADX 14 >= 20 and above 3 candles ago
Stop = close - 1.5 ATR, take-profit = close + 3 ATR (ATR 14), time limit 24 candles (96h), as tested."""
from strategy import ohlcv

ADX_MIN, STOP_ATR, TP_ATR = 20, 1.5, 3.0
HOLD_MIN = 24 * 4 * 60
FRESH_MS = 15 * 60_000  # the test entered at the signal close: later than this after the close is a different trade


def atr_s(h, l, c, n=14):
    """Wilder ATR series seeded on the first true range: research_mom.atr_s, which the backtest used."""
    out, a = [None] * len(c), None
    for i in range(1, len(c)):
        tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        a = tr if a is None else (a * (n - 1) + tr) / n
        out[i] = a if i >= n else None
    return out


def adx_s(h, l, c, n=14):
    """Wilder ADX series: research_mom.adx_s, which the backtest used."""
    out, s_tr, s_p, s_m, a = [None] * len(c), 0.0, 0.0, 0.0, None
    for i in range(1, len(c)):
        tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        up, dn = h[i] - h[i - 1], l[i - 1] - l[i]
        p, m = (up if up > dn and up > 0 else 0.0), (dn if dn > up and dn > 0 else 0.0)
        s_tr, s_p, s_m = s_tr - s_tr / n + tr, s_p - s_p / n + p, s_m - s_m / n + m
        if i >= n and s_tr:
            pdi, mdi = 100 * s_p / s_tr, 100 * s_m / s_tr
            dx = 100 * abs(pdi - mdi) / (pdi + mdi) if pdi + mdi else 0.0
            a = dx if a is None else (a * (n - 1) + dx) / n
            out[i] = a if i >= 2 * n else None
    return out


def _band(c, i):
    """Bollinger (20) middle and standard deviation at candle i."""
    w = c[i - 19:i + 1]
    m = sum(w) / 20
    return m, (sum((x - m) ** 2 for x in w) / 20) ** 0.5


def signal(rows, price, now_ms):
    """bot.enter() info when the last closed 4h candle signals and closed under FRESH_MS ago, else None.
    stop_pct / tp_pct are from `price` to the levels set at the signal close."""
    if len(rows) < 141 or now_ms - int(rows[-1][6]) > FRESH_MS:
        return None
    _, h, l, c, _ = ohlcv(rows)
    i, price = len(c) - 1, float(price)
    don = lambda j, n: (max(h[j - n + 1:j + 1]) + min(l[j - n + 1:j + 1])) / 2
    a, b = (don(i - 26, 9) + don(i - 26, 26)) / 2, don(i - 26, 52)
    s = 1 if c[i] > max(a, b) and a > b else -1 if c[i] < min(a, b) and a < b else 0
    (m, sd), (m0, sd0) = _band(c, i), _band(c, i - 1)
    if not s or not s * (c[i] - m - s * 2 * sd) > 0 >= s * (c[i - 1] - m0 - s * 2 * sd0):
        return None
    width = [4 * sd_ / m_ for m_, sd_ in (_band(c, j) for j in range(i - 60, i + 1))]
    if min(width[-6:]) > sorted(width)[12]:  # 20th percentile of 61 values (numpy's default, exact at 61)
        return None
    adx, atr = adx_s(h, l, c), atr_s(h, l, c)
    if adx[i] is None or adx[i - 3] is None or adx[i] < ADX_MIN or adx[i] <= adx[i - 3]:
        return None
    stop_px, tp_px = c[i] - s * STOP_ATR * atr[i], c[i] + s * TP_ATR * atr[i]
    stop, tp = s * (price - stop_px) / price * 100, s * (tp_px - price) / price * 100
    if not 0.1 <= stop <= 4.0 or tp < stop:  # 4% = the 15x safety stop; tp < stop: price ran, not the tested trade
        return None
    return {"side": "LONG" if s > 0 else "SHORT", "strategy": "구름 4h", "stop_pct": round(stop, 3),
            "tp_pct": round(tp, 3), "hold_min": HOLD_MIN, "adx": round(adx[i], 1)}
