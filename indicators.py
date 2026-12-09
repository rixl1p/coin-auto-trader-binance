"""Plain-Python indicators. Inputs are lists of floats, oldest first. Wilder smoothing for RSI/ATR/ADX."""


def ema(values, n):
    """EMA series, seeded with the SMA of the first n values. Entries before that are None."""
    out = [None] * len(values)
    if len(values) < n:
        return out
    e, k = sum(values[:n]) / n, 2 / (n + 1)
    out[n - 1] = e
    for i in range(n, len(values)):
        e = values[i] * k + e * (1 - k)
        out[i] = e
    return out


def _smooth(values, n):
    a = sum(values[:n]) / n
    for v in values[n:]:
        a = (a * (n - 1) + v) / n
    return a


def rsi(closes, n=14):
    d = [b - a for a, b in zip(closes, closes[1:])]
    gain, loss = _smooth([max(x, 0) for x in d], n), _smooth([max(-x, 0) for x in d], n)
    return 100.0 if loss == 0 else 100 - 100 / (1 + gain / loss)


def mfi(h, l, c, v, n=14):
    """Money Flow Index of the last n bars: RSI weighted by volume."""
    tp = [(a + b + d) / 3 for a, b, d in zip(h, l, c)]
    pos = sum(tp[i] * v[i] for i in range(len(tp) - n, len(tp)) if tp[i] > tp[i - 1])
    neg = sum(tp[i] * v[i] for i in range(len(tp) - n, len(tp)) if tp[i] < tp[i - 1])
    return 100.0 if neg == 0 else 100 - 100 / (1 + pos / neg)


def supertrend(h, l, c, n=10, mult=3.0):
    """Supertrend direction of the last bar: +1 up, -1 down (Wilder ATR, standard band carry-over rules)."""
    a, d, fu, fl = None, 1, 0.0, 0.0
    for i in range(1, len(c)):
        tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        a = tr if a is None else (a * (n - 1) + tr) / n
        mid = (h[i] + l[i]) / 2
        bu, bl = mid + mult * a, mid - mult * a
        fu = bu if bu < fu or c[i - 1] > fu or fu == 0 else fu
        fl = bl if bl > fl or c[i - 1] < fl else fl
        d = 1 if c[i] > fu else -1 if c[i] < fl else d
    return d


def _true_ranges(h, l, c):
    return [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, len(c))]


def atr(h, l, c, n=14):
    return _smooth(_true_ranges(h, l, c), n)


def adx(h, l, c, n=14):
    tr = _true_ranges(h, l, c)
    pdm, mdm = [], []
    for i in range(1, len(h)):
        up, down = h[i] - h[i - 1], l[i - 1] - l[i]
        pdm.append(up if up > down and up > 0 else 0.0)
        mdm.append(down if down > up and down > 0 else 0.0)
    s_tr, s_p, s_m = sum(tr[:n]), sum(pdm[:n]), sum(mdm[:n])
    dxs = []
    for i in range(n, len(tr) + 1):
        if i > n:
            s_tr += tr[i - 1] - s_tr / n
            s_p += pdm[i - 1] - s_p / n
            s_m += mdm[i - 1] - s_m / n
        pdi, mdi = (100 * s_p / s_tr, 100 * s_m / s_tr) if s_tr else (0, 0)
        dxs.append(100 * abs(pdi - mdi) / (pdi + mdi) if pdi + mdi else 0.0)
    return _smooth(dxs, n)


def di(h, l, c, n=14):
    """+DI and -DI of the last bar (Wilder)."""
    tr = _true_ranges(h, l, c)
    pdm = [max(h[i] - h[i - 1], 0) if h[i] - h[i - 1] > l[i - 1] - l[i] else 0.0 for i in range(1, len(h))]
    mdm = [max(l[i - 1] - l[i], 0) if l[i - 1] - l[i] > h[i] - h[i - 1] else 0.0 for i in range(1, len(h))]
    s_tr, s_p, s_m = _smooth(tr, n), _smooth(pdm, n), _smooth(mdm, n)
    return (100 * s_p / s_tr, 100 * s_m / s_tr) if s_tr else (0.0, 0.0)


def bollinger(c, n=20, k=2.0):
    """(middle, upper, lower) of the last bar."""
    w = c[-n:]
    m = sum(w) / n
    sd = (sum((x - m) ** 2 for x in w) / n) ** 0.5
    return m, m + k * sd, m - k * sd


def swings(h, l, n):
    """Swing highs/lows: a bar that is the highest high (lowest low) of n bars on each side. Returns [(index, price)]."""
    highs = [(i, h[i]) for i in range(n, len(h) - n) if h[i] == max(h[i - n:i + n + 1])]
    lows = [(i, l[i]) for i in range(n, len(l) - n) if l[i] == min(l[i - n:i + n + 1])]
    return highs, lows
