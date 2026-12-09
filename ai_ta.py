"""Indicator library for AI-written strategies (AUTONOMY_PLAN.md phase 4). Pure Python, causal: value i uses candles
0..i only, NaN while warming up. A strategy file may import only this module and math (ai_guard.py checks).
Every function takes plain lists (oldest first) and returns a list of the same length.
Most of them are the bot's own, already tested implementations."""
import math

import btc_signal as _bs
import combo_engine as _ce
import tv_engine as _te

NAN = float("nan")
isnan = math.isnan


def ema(x, n):
    return _te.ema(x, n)


def sma(x, n):
    return _te.sma(x, n)


def rsi(c, n=14):
    return _ce._rsi(c, n)


def atr(h, l, c, n=14):
    return _ce._atr(h, l, c, n)


def adx(h, l, c, n=14):
    return _ce._adx(h, l, c, n)


def supertrend(h, l, c, n=10, m=3.0):
    """+1 up / -1 down / 0 warming up."""
    return _bs.st_dir(h, l, c, n, m)


def vidya_trend(h, l, c):
    """Volumatic VIDYA [BigBeluga] trend: +1 / -1 / 0."""
    return _te.vidya_trend(h, l, c)


def qqe(c):
    """QQE (RSI 14, 5, 4.236) trend: +1 / -1 / 0."""
    return _te.qqe(_ce._rsi(c))


def wavetrend(h, l, c):
    """(wt1, wt2) WaveTrend [LazyBear]."""
    return _te.wavetrend(h, l, c)


def psar(h, l):
    """Parabolic SAR direction: +1 / -1."""
    return _bs.psar(h, l)


def heikin(o, h, l, c):
    """Heikin-Ashi colour: +1 / -1."""
    return _bs.heikin(o, h, l, c)


def stdev(x, n):
    out = [NAN] * len(x)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        m = sum(w) / n
        out[i] = (sum((v - m) ** 2 for v in w) / n) ** 0.5
    return out


def bollinger(c, n=20, k=2.0):
    """(middle, upper, lower)."""
    m, s = sma(c, n), stdev(c, n)
    return m, [a + k * b for a, b in zip(m, s)], [a - k * b for a, b in zip(m, s)]


def highest(x, n):
    """Max of the last n values including i."""
    return [max(x[i - n + 1:i + 1]) if i >= n - 1 else NAN for i in range(len(x))]


def lowest(x, n):
    return [min(x[i - n + 1:i + 1]) if i >= n - 1 else NAN for i in range(len(x))]


def macd(c, fast=12, slow=26, signal=9):
    """(macd line, signal line, histogram)."""
    line = [a - b for a, b in zip(ema(c, fast), ema(c, slow))]
    sig = ema([0.0 if isnan(v) else v for v in line], signal)
    return line, sig, [a - b for a, b in zip(line, sig)]


def roc(c, n):
    """% change over n candles."""
    return [(c[i] / c[i - n] - 1) * 100 if i >= n and c[i - n] else NAN for i in range(len(c))]


def higher(series_fn, t, o, h, l, c, v, factor):
    """Apply an indicator on the higher timeframe's closed candles and map it back to 15m indexes (causal).
    series_fn(dict of lists over the higher candles) -> list over the higher candles."""
    n = len(c)
    bounds, start = [], 0
    for i in range(1, n + 1):
        if i == n or t[i] // (900_000 * factor) != t[start] // (900_000 * factor):
            bounds.append((start, i - 1))
            start = i
    full = bounds[:-1] if bounds and (t[bounds[-1][1]] + 900_000) % (900_000 * factor) else bounds
    hc = {"t": [t[s] for s, e in full], "o": [o[s] for s, e in full], "h": [max(h[s:e + 1]) for s, e in full],
          "l": [min(l[s:e + 1]) for s, e in full], "c": [c[e] for s, e in full], "v": [sum(v[s:e + 1]) for s, e in full]}
    vals = series_fn(hc) if full else []
    out, k = [NAN] * n, -1
    for i in range(n):
        while k + 1 < len(full) and full[k + 1][1] <= i:
            k += 1
        if k >= 0:
            out[i] = vals[k]
    return out
