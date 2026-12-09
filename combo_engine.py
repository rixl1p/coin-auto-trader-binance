"""Five combo engines from research_many_combo.py (owner 2026-11-29: "combine setups"; paper only until the owner
switches one live). Each = one research_many setup on closed 15m candles + the conditions found on the older ~134 days
and held on both halves of the recent 90 days (also one position at a time). Entry at the next 15m open, 15m ATR14.
  combo_a  short: big bearish 15m candle (body > 2 ATR, close in its lowest 20%, 1h downtrend), candle closing before
           07:00 UTC, 15m ATR >= 0.6% of price, price not in the lowest quarter of its 24h range            exit E2 (stop 2 ATR + 2 ATR trailing)
  combo_b  short: the same big bearish candle while BTC fell 1.19%+ in the last hour, volume <= 4.6x  exit E1 (1.5 / 3 ATR)
  combo_c  long:  big bullish candle (mirror) on volume >= 4.06x with ADX >= 35.8                       exit E2
  combo_d  short: coin up 23.9%+ in 24h and RSI14 drops back under 75 (RSI <= 68.8 at the signal)       exit E2
  combo_e  short: volume >= 3x with an upper wick > 2 bodies at a new 24h high, BTC down 0.15%+ in the last hour,
           close at most 2.66 ATR above EMA50                                                            exit E1
  combo_f  long:  MACD(12,26,9) histogram > 0 with MFI14 <= 20 (YouTube video rule), volume <= 0.3x the 20-candle
           average, 15m ATR >= 0.7% of price (research_combo2 2026-12-03)                             exit E2
           combo_f_live is the same signal under its own switch (owner: paper record + live trading)
  combo_g  long:  24h move >= +9.28%, close 12.64%+ under the 24h high, last closed 1h candle's RSI14 >= 68.6
           (research_prepump.py 2026-12-03: 16-19x the base rate of a +8% move within 4h)       exit E2
  combo_h  long:  the 1h candle that just closed has RSI14 < 30 and closes under the lower Bollinger band (20, 2),
           the hour before did not (freqtrade BbandRsi); stop 1.5 x 1h ATR, take 2R, 48h      exit EH
Pure Python (the server has no numpy); the formulas are research_many.py's (checked against it in test_bot.py)."""
import engines

TF = 900_000
NAMES = [n for n in engines.NEW if n.startswith("combo_")]  # labels live in engines.NEW
E1 = {"stop_atr": 1.5, "tp_r": 2.0, "trail_atr": None}  # take = 2 R = 3 ATR
E2 = {"stop_atr": 2.0, "tp_r": None, "trail_atr": 2.0}
EXIT = {"combo_a": E2, "combo_b": E1, "combo_c": E2, "combo_d": E2, "combo_e": E1, "combo_f": E2, "combo_f_live": E2, "combo_g": E2,
        "combo_h": {"stop_atr": 1.5, "tp_r": 2.0, "trail_atr": None}}
for _n in NAMES:
    engines.register(_n, {"mode": "paper", "timeframe": "15m", "atr_period": 14, "multiplier": 0, **EXIT[_n],
                          "max_stop_pct": 100.0, "hold_hours": 48 if _n == "combo_h" else 24, "max_notional_usdt": 50, "cost_pct": 0.14,
                          "max_paper_open": 30, "exit_on_flip": False})
NAN = float("nan")


def _ema(x, n):
    out, a, v = [], 2 / (n + 1), None
    for i, xi in enumerate(x):
        v = xi if v is None else v + a * (xi - v)
        out.append(v if i >= n - 1 else NAN)
    return out


def _wilder(x, n):
    out, v = [], NAN
    for i in range(len(x)):
        if i == n:
            v = sum(x[1:n + 1]) / n
        elif i > n:
            v = (v * (n - 1) + x[i]) / n
        out.append(v)
    return out


def _rsi(c, n=14):
    d = [0.0] + [c[i] - c[i - 1] for i in range(1, len(c))]
    up, dn = _wilder([max(x, 0.0) for x in d], n), _wilder([max(-x, 0.0) for x in d], n)
    return [100 - 100 / (1 + u / (w if w else 1e-12)) for u, w in zip(up, dn)]


def _atr(h, l, c, n=14):
    pc = [c[0]] + c[:-1]
    return _wilder([max(h[i] - l[i], abs(h[i] - pc[i]), abs(l[i] - pc[i])) for i in range(len(c))], n)


def _adx(h, l, c, n=14):
    um = [0.0] + [h[i] - h[i - 1] for i in range(1, len(h))]
    dm = [0.0] + [l[i - 1] - l[i] for i in range(1, len(l))]
    pdm = [u if u > d_ and u > 0 else 0.0 for u, d_ in zip(um, dm)]
    mdm = [d_ if d_ > u and d_ > 0 else 0.0 for u, d_ in zip(um, dm)]
    a = _atr(h, l, c, n)
    pw, mw = _wilder(pdm, n), _wilder(mdm, n)
    dx = []
    for p_, m_, a_ in zip(pw, mw, a):
        pdi, mdi = 100 * p_ / a_, 100 * m_ / a_
        x = 100 * abs(pdi - mdi) / (pdi + mdi if pdi + mdi else 1e-12)
        dx.append(0.0 if x != x else x)  # NaN -> 0, as research_many's nan_to_num
    return _wilder(dx, n)


def trend_1h(rows_1h, close_ms):
    """+1 up / -1 down / 0 from the last 1h candle closed by close_ms: close vs EMA50 and EMA20 vs EMA50."""
    rows = [r for r in rows_1h if int(r[6]) <= close_ms]
    if len(rows) < 50:
        return 0
    c = [float(r[4]) for r in rows]
    e20, e50 = _ema(c, 20)[-1], _ema(c, 50)[-1]
    return 1 if c[-1] > e50 and e20 > e50 else -1 if c[-1] < e50 and e20 < e50 else 0


def signals(cands, rows_1h, btc):
    """cands: clean closed 15m candles (open_ms, o, h, l, c, v, ...), oldest first, >= 250; btc: the same for BTCUSDT.
    -> {engine: signal} for the last candle."""
    if len(cands) < 250:
        return {}
    o, h, l, c, v = ([float(x[k]) for x in cands] for k in (1, 2, 3, 4, 5))
    i = len(c) - 1
    t, close_ms = int(cands[i][0]), int(cands[i][0]) + TF - 1
    A, R = _atr(h, l, c), _rsi(c)
    if A[i] != A[i] or A[i - 1] != A[i - 1]:
        return {}
    body, rng = abs(c[i] - o[i]), h[i] - l[i]
    v20 = sum(v[i - 20:i]) / 20
    vol = v[i] / v20 if v20 else NAN
    lo96, hi96 = min(l[i - 95:i + 1]), max(h[i - 95:i + 1])
    pos = (c[i] - lo96) / max(hi96 - lo96, 1e-12)
    hour = (close_ms // 3_600_000) % 24
    tr = trend_1h(rows_1h, close_ms)
    bi = {int(x[0]): k for k, x in enumerate(btc)}.get(t)
    btc1h = (float(btc[bi][4]) / float(btc[bi - 4][4]) - 1) * 100 if bi is not None and bi >= 4 else None
    big = body > 2 * A[i - 1]
    bear_big = big and c[i] < o[i] and h[i] - c[i] > 0.8 * rng and tr == -1
    bull_big = big and c[i] > o[i] and c[i] - l[i] > 0.8 * rng and tr == 1
    out = {}
    # owner 2026-12-03: window widened to UTC 0-6 with 15m ATR >= 0.6% of price (research_combo2 rerun: positive one
    # position at a time in the older period and both recent halves; UTC 2..10 all positive, so not a lone spike)
    if bear_big and hour <= 6 and A[i] / c[i] * 100 >= 0.6 and pos >= 0.252:
        out["combo_a"] = ("SHORT", "장대 음봉 + 한국 9~15시 + 변동성 0.6%+ + 24h 저점권 아님")
    if bear_big and btc1h is not None and -btc1h >= 1.191 and vol <= 4.605:
        out["combo_b"] = ("SHORT", f"장대 음봉 + BTC 1h {btc1h:+.2f}%")
    if bull_big and vol >= 4.06 and _adx(h, l, c)[i] >= 35.813:
        out["combo_c"] = ("LONG", f"장대 양봉 + 거래량 {vol:.1f}배 + ADX")
    if i >= 96:
        mv24 = c[i] / c[i - 96] * 100 - 100
        if mv24 >= 23.863 and R[i] < 75 <= R[i - 1] and R[i] <= 68.807:
            out["combo_d"] = ("SHORT", f"24h {mv24:+.1f}% 급등 후 RSI {R[i]:.0f}")
    uw = h[i] - max(o[i], c[i])
    e50 = _ema(c, 50)[i]
    if (v[i] > 3 * v20 and uw > 2 * body and h[i] >= max(h[i - 96:i]) and btc1h is not None and -btc1h >= 0.15
            and (c[i] - e50) / A[i] <= 2.664):
        out["combo_e"] = ("SHORT", f"24h 고점 윗꼬리 + 거래량 {vol:.1f}배 + BTC 1h {btc1h:+.2f}%")
    if vol <= 0.3 and A[i] / c[i] * 100 >= 0.7:
        m = [a - b for a, b in zip(_ema(c, 12), _ema(c, 26))]
        sg = _ema([0.0 if x != x else x for x in m], 9)
        tp = [(h[k] + l[k] + c[k]) / 3 for k in range(i - 15, i + 1)]
        up = sum(tp[k] * v[i - 15 + k] for k in range(2, 16) if tp[k] > tp[k - 1])
        dn = sum(tp[k] * v[i - 15 + k] for k in range(2, 16) if tp[k] < tp[k - 1])
        mfi = 100 - 100 / (1 + up / max(dn, 1e-12))
        if m[i] - sg[i] > 0 and mfi <= 20:
            why = f"MACD 히스토 + MFI {mfi:.0f} + 거래량 {vol:.2f}배 + ATR {A[i] / c[i] * 100:.2f}%"
            out["combo_f"] = out["combo_f_live"] = ("LONG", why)
    if i >= 96 and rows_1h:
        mv24 = c[i] / c[i - 96] * 100 - 100
        dist_hi = (1 - c[i] / hi96) * 100
        if mv24 >= 9.279 and dist_hi >= 12.636:
            closed1h = [float(r[4]) for r in rows_1h if int(r[0]) + 3_600_000 - 1 <= close_ms]
            r1h = _rsi(closed1h)[-1] if len(closed1h) >= 30 else NAN
            if r1h >= 68.61:
                out["combo_g"] = ("LONG", f"24h {mv24:+.1f}%, 고점 대비 -{dist_hi:.1f}%, 1h RSI {r1h:.0f}")
    res = {n: {"side": s, "signal_t": t, "close": c[i], "atr": A[i], "trend": str(t), "entry_type": "조합",
               "reason": why} for n, (s, why) in out.items()}
    h_sig = _bband_rsi_1h(rows_1h, close_ms)
    if h_sig:
        res["combo_h"] = {"side": "LONG", "signal_t": t, "close": c[i], "atr": h_sig[0], "trend": str(h_sig[1]),
                          "entry_type": "조합", "reason": h_sig[2]}
    return res


def _bband_rsi_1h(rows_1h, close_ms):
    """(1h ATR14, 1h open time, reason) when the 1h candle closing with this 15m candle has RSI14 < 30 and closes under
    the lower Bollinger band (20, 2) and the hour before did not; else None."""
    if not rows_1h or (close_ms + 1) % 3_600_000:
        return None
    rows = [r for r in rows_1h if int(r[0]) + 3_600_000 - 1 <= close_ms][-200:]
    if len(rows) < 60 or int(rows[-1][0]) + 3_600_000 - 1 != close_ms:
        return None
    h, l, c = ([float(r[k]) for r in rows] for k in (2, 3, 4))
    R, A = _rsi(c), _atr(h, l, c)

    def hit(j):
        w = c[j - 19:j + 1]
        m = sum(w) / 20
        sd = (sum((x - m) ** 2 for x in w) / 20) ** 0.5
        return R[j] < 30 and c[j] < m - 2 * sd
    j = len(c) - 1
    if hit(j) and not hit(j - 1) and A[j] == A[j]:
        return A[j], int(rows[-1][0]), f"1h RSI {R[j]:.0f} + 볼린저 하단 아래"
    return None


_CACHE = {}


def scan(name, symbol, cands, rows_1h, btc):
    """One engine's signal on the last closed 15m candle; all five are computed once per coin per candle."""
    if not cands:
        return None
    key = (symbol, cands[-1][0])
    if key not in _CACHE:
        if len(_CACHE) > 2000:
            _CACHE.clear()
        _CACHE[key] = signals(cands, rows_1h, btc)
    return _CACHE[key].get(name)
