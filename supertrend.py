"""Supertrend, one calculation for live trading and backtests (owner's spec 2026-11-28).
- True range: max(high - low, |high - previous close|, |low - previous close|); the first candle uses high - low.
- ATR: Wilder's, seeded with the simple average of the first `period` true ranges (valid from candle period - 1).
- Basic bands: (high + low) / 2 -+ multiplier x ATR. Final bands carry over (TradingView rules):
  upper = basic upper if it is lower than the previous final upper or the previous close was above it, else carry;
  lower = basic lower if it is higher than the previous final lower or the previous close was below it, else carry.
- Direction +1 / -1: turns up when the close is above the previous final upper band, down when below the previous
  final lower band; the line is the final lower band in an uptrend, the final upper band in a downtrend.
- Only closed candles: clean() drops the candle still forming, sorts, removes duplicates and fills short gaps; a
  direction counts only after the warm-up (WARMUP_X x period candles), before that it is None.
Pure Python: the server has no numpy."""

WARMUP_X = 3
MAX_GAP_FILL = 12  # longer gaps restart the series (the ATR would be stale)


def clean(rows, tf_ms, now_ms):
    """Binance kline rows -> [(open_ms, o, h, l, c, v, taker_buy)] closed candles, oldest first, one per open time.
    Short gaps are filled with flat candles at the last close (volume 0); after a longer gap only the newer part is
    kept."""
    by_t = {}
    for r in rows:
        t = int(r[0])
        if t + tf_ms <= now_ms:  # closed: the candle's end has passed
            by_t[t] = (t, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]),
                       float(r[9]) if len(r) > 9 else 0.0)
    out = []
    for t in sorted(by_t):
        if out and t - out[-1][0] > tf_ms:
            missing = (t - out[-1][0]) // tf_ms - 1
            if missing > MAX_GAP_FILL:
                out = []
            else:
                pc = out[-1][4]
                out += [(out[-1][0] + k * tf_ms, pc, pc, pc, pc, 0.0, 0.0) for k in range(1, missing + 1)]
        out.append(by_t[t])
    return out


def series(candles, period=10, mult=3.0):
    """Per candle: (atr, line, direction) with direction None during the warm-up."""
    n = len(candles)
    out = [(None, None, None)] * n
    if n < period:
        return out
    trs = []
    for i, (_, _, h, l, _, _, _) in enumerate(candles):
        pc = candles[i - 1][4] if i else None
        trs.append(h - l if pc is None else max(h - l, abs(h - pc), abs(l - pc)))
    atr = sum(trs[:period]) / period
    fu = fl = None
    d = 1
    for i in range(period - 1, n):
        if i >= period:
            atr = (atr * (period - 1) + trs[i]) / period
        _, _, h, l, c, _, _ = candles[i]
        mid = (h + l) / 2
        bu, bl = mid + mult * atr, mid - mult * atr
        if fu is None:
            nu, nl = bu, bl
        else:
            pc = candles[i - 1][4]
            nu = bu if bu < fu or pc > fu else fu
            nl = bl if bl > fl or pc < fl else fl
            if d == -1 and c > fu:
                d = 1
            elif d == 1 and c < fl:
                d = -1
        fu, fl = nu, nl
        out[i] = (atr, fl if d == 1 else fu, d if i >= WARMUP_X * period else None)
    return out


def flip(candles, st, i=-1):
    """'LONG' / 'SHORT' when candle i (closed) turned the direction, its close on the new side of the line."""
    (_, _, prev), (_, line, cur) = st[i - 1], st[i]
    if prev is None or cur is None:
        return None
    c = candles[i][4]
    if prev == -1 and cur == 1 and c > line:
        return "LONG"
    if prev == 1 and cur == -1 and c < line:
        return "SHORT"
    return None
