"""Two TradingView-indicator engines from research_tv.py (owner 2026-11-30: "bring every TradingView indicator, find
the best combinations and put them in"). Paper only until the owner switches one live. Closed 15m candles, entry at the
next open, exit E2 (stop 2 ATR14 + 2 ATR trailing), 24h limit.
  tv_a  long: Volumatic VIDYA [BigBeluga] trend turns up on this candle while QQE (RSI 14, 5, 4.236) is still down
  tv_b  long: WaveTrend [LazyBear] crosses up below -53, close down 2.8%+ over the last 12 candles, QQE not down
Pure Python (the server has no numpy); the formulas are tv_indicators.py / research_bigbeluga.py's, checked against
them in test_bot.py. VIDYA keeps state from band crosses and ATR200, so it needs a long history: ROWS candles."""
import math

import combo_engine as ce
import engines

ROWS = 1500  # 15m candles fetched (Binance max; 1499 closed) (~15.6 days): ATR200's seed and the VIDYA trend state have settled by the newest one
NAMES = [n for n in engines.NEW if n.startswith("tv_")]
for _n in NAMES:
    engines.register(_n, {"mode": "paper", "timeframe": "15m", "atr_period": 14, "multiplier": 0, **ce.E2,
                          "max_stop_pct": 100.0, "hold_hours": 24, "max_notional_usdt": 50, "cost_pct": 0.14,
                          "max_paper_open": 30, "exit_on_flip": False})
NAN = float("nan")
isnan = math.isnan


def ema(x, n):
    """research_many.ema exactly: a NaN input restarts the average at the next value; NaN before index n - 1."""
    out, a, v = [], 2 / (n + 1), NAN
    for i, xi in enumerate(x):
        v = xi if isnan(v) else v + a * (xi - v)
        out.append(v if i >= n - 1 else NAN)
    return out


def sma(x, n):
    out = [NAN] * len(x)
    for i in range(n - 1, len(x)):
        out[i] = sum(x[i - n + 1:i + 1]) / n  # NaN inside the window -> NaN, as numpy
    return out


def vidya_trend(h, l, c, length=10, mom=20, dist=2.0):
    d = [NAN] + [c[i] - c[i - 1] for i in range(1, len(c))]
    up = [x if x >= 0 else 0.0 for x in d]  # NaN -> 0.0 as np.where(d >= 0, d, 0)
    dn = [0.0 if x >= 0 else -x for x in d]  # NaN stays NaN, as np.where(d >= 0, 0, -d)
    a, v, raw = 2 / (length + 1), 0.0, []
    for i in range(len(c)):
        if i >= mom - 1:
            su, sd = sum(up[i - mom + 1:i + 1]), sum(dn[i - mom + 1:i + 1])
            k = NAN if isnan(sd) or su + sd == 0 else abs(su - sd) / (su + sd)
            if not isnan(k):
                v = a * k * c[i] + (1 - a * k) * v
        raw.append(v)
    vid, at = sma(raw, 15), ce._atr(h, l, c, 200)
    tr, state = [0] * len(c), 0
    for i in range(1, len(c)):
        hi, lo, phi, plo = vid[i] + dist * at[i], vid[i] - dist * at[i], vid[i - 1] + dist * at[i - 1], vid[i - 1] - dist * at[i - 1]
        if c[i] > hi and c[i - 1] <= phi:
            state = 1
        if c[i] < lo and c[i - 1] >= plo:
            state = -1
        tr[i] = state
    return tr


def qqe(rsi, sf=5, f=4.236):
    r = ema([50.0 if isnan(x) else x for x in rsi], sf)
    dar = [x * f for x in ema(ema([NAN] + [abs(r[i] - r[i - 1]) for i in range(1, len(r))], 27), 27)]
    lb, sb, tr = NAN, NAN, [0] * len(rsi)
    for i in range(1, len(rsi)):
        if isnan(dar[i]):
            continue
        nl, ns, plb, psb = r[i] - dar[i], r[i] + dar[i], lb, sb
        lb = max(plb, nl) if not isnan(plb) and r[i - 1] > plb and r[i] > plb else nl
        sb = min(psb, ns) if not isnan(psb) and r[i - 1] < psb and r[i] < psb else ns
        if not isnan(psb) and r[i] > psb >= r[i - 1]:
            tr[i] = 1
        elif not isnan(plb) and r[i] < plb <= r[i - 1]:
            tr[i] = -1
        else:
            tr[i] = tr[i - 1]
    return tr


def wavetrend(h, l, c):
    tp = [(a + b + d) / 3 for a, b, d in zip(h, l, c)]
    esa = ema(tp, 10)
    dd = ema([abs(t - e) if not isnan(e) else NAN for t, e in zip(tp, esa)], 10)
    ci = [(t - e) / (0.015 * d) if not (isnan(d) or isnan(e) or d == 0) else NAN for t, e, d in zip(tp, esa, dd)]
    wt1 = ema(ci, 21)
    return wt1, sma(wt1, 4)


def signals(cands):
    """cands: clean closed 15m candles (open_ms, o, h, l, c, ...), oldest first -> {engine: signal} for the last one."""
    if len(cands) < 300:
        return {}
    h, l, c = ([float(x[k]) for x in cands] for k in (2, 3, 4))
    i, A = len(c) - 1, ce._atr(h, l, c)
    if isnan(A[i]):
        return {}
    q = qqe(ce._rsi(c))
    out = {}
    v = vidya_trend(h, l, c)
    if v[i] == 1 and v[i - 1] != 1 and q[i] == -1:
        out["tv_a"] = "VIDYA 상승 전환 + QQE 아직 하락"
    w1, w2 = wavetrend(h, l, c)
    roc = c[i] / c[i - 12] * 100 - 100
    if w1[i] > w2[i] and w1[i - 1] <= w2[i - 1] and w1[i] < -53 and q[i] != -1 and roc <= -2.813:
        out["tv_b"] = f"WaveTrend {w1[i]:.0f} 상향 교차 + 3시간 {roc:+.1f}%"
    t = int(cands[i][0])
    return {n: {"side": "LONG", "signal_t": t, "close": c[i], "atr": A[i], "trend": str(t), "entry_type": "TV지표",
                "reason": why} for n, why in out.items()}


_CACHE = {}


def scan(name, symbol, cands):
    if not cands:
        return None
    key = (symbol, cands[-1][0])
    if key not in _CACHE:
        if len(_CACHE) > 2000:
            _CACHE.clear()
        _CACHE[key] = signals(cands)
    return _CACHE[key].get(name)
