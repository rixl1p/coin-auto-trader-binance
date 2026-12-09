"""SHORT_SUPERTREND_ENGINE (owner's specs 2026-11-28): Supertrend alone decides direction, entry and exit - no EMA,
RSI, MACD, VWAP, CVD, volume, order book or open interest.
- Signal: on a CLOSED candle the direction turns from +1 to -1 and the close is under the line (supertrend.flip);
  confirmation 'close' acts on that candle, 'next' waits for the next candle to close still at -1.
- Entry: at the open of the candle after the confirmation (paper) / a market order right after it (live).
- One entry per downtrend: a trend is named by the candle it began on; once entered, no other entry in it.
  Entry 'flip' only at the turn; 'flip+reconfirm' may also enter later in a downtrend not yet traded, when a candle
  reaches up to the line (within reconfirm_atr x ATR) and closes back under it.
- max_entry_atr: no entry when the close is already more than this many ATRs beyond the line (chasing);
  reconfirm_max_bars: re-confirmation entries only in a trend at most this many candles old.
- Exit: the direction turning back (+1) on a closed candle (at the next open), the stop stop_atr x ATR from entry,
  the ATR trailing stop trail_atr x ATR behind the best price, an optional take-profit tp_r x the stop.
- The pure Supertrend long of the owner's second spec is the mirror; 'long' is off by default because longs belong
  to LONG_HUNTER (first spec). Defaults are standard values, not tested optima (research_st.py compares settings)."""
import logging

import engines
import supertrend as stx

log = logging.getLogger("bot")
NAME = "supertrend"
DEFAULTS = {"mode": "paper", "short": True, "long": False, "timeframe": "5m", "atr_period": 10, "multiplier": 3.0,
            "confirmation": "close", "entry": "flip", "reconfirm_atr": 0.25, "reconfirm_max_bars": None,
            "max_entry_atr": None, "slow_profit_min": None, "slow_profit_pct": 0.3, "stop_atr": 2.0, "trail_atr": 2.0,
            "tp_r": None, "max_stop_pct": 4.0, "max_notional_usdt": 50, "cost_pct": 0.14, "max_paper_open": 30}
# owner's choice (2026-11-28): paper records on 5m and 3m side by side, longs and shorts (each its own file and book)
# research_st3m.py (owner's spot-picking study, 106 coins x 60 days of 3m): the one condition set that made money in
# both halves - a 3m turn up on a coin down 3.4%+ over 24h while BTC rose 0.24%+ in the last hour (1021 trades +0.29% /
# 1762 trades +0.12% per trade after costs; the owner's XMR long was this). Paper first; context filters live in bot.py.
INSTANCES = {"supertrend": {"long": True}, "supertrend_3m": {"timeframe": "3m", "long": True},
             "supertrend_3m_bounce": {"timeframe": "3m", "long": True, "short": False, "btc_move1h_min": 0.24,
                                      "move24h_max": -3.36}}
for _name, _over in INSTANCES.items():
    engines.register(_name, {**DEFAULTS, **_over})
TF_MS = {"1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
_LOGGED = {}  # symbol -> last candle logged


def trend_start(st, i):
    """Open-time index of the candle where the direction held at candle i began."""
    d = st[i][2]
    j = i
    while j > 0 and st[j - 1][2] == d:
        j -= 1
    return j


def evaluate(cands, st, cfg, traded, i=None):
    """cands / st: closed candles and their supertrend.series; i: the candle just closed (default the last; backtests
    pass it so live and backtest use this one function). traded: {trend start ms: True} already entered.
    Returns {side, entry_type, trend, signal_t, close, atr, line, reason} or None."""
    i = len(cands) - 1 if i is None else i
    if i < 3 or st[i][2] is None:
        return None
    sides = {"SHORT": cfg["short"], "LONG": cfg["long"]}
    if cfg["confirmation"] == "next":  # the turn was the candle before, and this one closed the same way
        sig = stx.flip(cands, st, i - 1)
        if sig and st[i][2] != st[i - 1][2]:
            sig = None
        prev = st[i - 2][2]
    else:
        sig = stx.flip(cands, st, i)
        prev = st[i - 1][2]
    far = lambda side: cfg.get("max_entry_atr") is not None and (
        (1 if side == "LONG" else -1) * (cands[i][4] - st[i][1]) / st[i][0] > cfg["max_entry_atr"])  # chasing
    if sig and sides[sig] and not far(sig):
        k = trend_start(st, i)
        if str(cands[k][0]) not in traded:
            return _sig(sig, "전환", cands, st, i, k, f"방향 {prev:+d} -> {st[i][2]:+d} 확정 ({cfg['confirmation']})")
    if cfg["entry"] == "flip+reconfirm":
        d = st[i][2]
        side = "SHORT" if d < 0 else "LONG"
        atr, line = st[i][0], st[i][1]
        _, o, h, l, c, _, _ = cands[i]
        touched = h >= line - cfg["reconfirm_atr"] * atr if d < 0 else l <= line + cfg["reconfirm_atr"] * atr
        back = c < line if d < 0 else c > line
        if sides[side] and touched and back and not far(side):
            k = trend_start(st, i)
            young = cfg.get("reconfirm_max_bars") is None or i - k <= cfg["reconfirm_max_bars"]
            if i - k >= 2 and young and str(cands[k][0]) not in traded:
                return _sig(side, "재확인", cands, st, i, k, "추세 중 선까지 되돌림 후 다시 선 반대쪽 마감")
    return None


def _sig(side, kind, cands, st, i, k, why):
    atr, line, _ = st[i]
    return {"side": side, "entry_type": kind, "trend": str(cands[k][0]), "signal_t": cands[i][0],
            "close": cands[i][4], "atr": atr, "line": line, "reason": why}


def exit_now(cands, st, side, i=None):
    """True when candle i (default the last closed) turned the direction against the position."""
    i = len(st) - 1 if i is None else i
    if i < 1 or st[i][2] is None or st[i - 1][2] is None:
        return False
    want = 1 if side == "LONG" else -1
    return st[i - 1][2] == want and st[i][2] == -want


def levels(side, px, atr, cfg):
    """(stop, take or None, trail distance or None) prices for an entry at px; None when the stop is too far."""
    s = 1 if side == "LONG" else -1
    stop = px - s * cfg["stop_atr"] * atr
    if abs(stop / px - 1) * 100 > cfg["max_stop_pct"]:
        return None
    take = px + s * cfg["tp_r"] * cfg["stop_atr"] * atr if cfg.get("tp_r") else None
    return stop, take, (cfg["trail_atr"] * atr if cfg.get("trail_atr") else None)


def scan(symbol, rows, cfg, traded, now_ms):
    """Live helper: raw kline rows of cfg['timeframe'] -> (signal or None, candles, series); logs the evaluation once
    per new candle."""
    cands = stx.clean(rows, TF_MS[cfg["timeframe"]], now_ms)
    st = stx.series(cands, cfg["atr_period"], cfg["multiplier"])
    sig = evaluate(cands, st, cfg, traded)
    if cands and st[-1][0] is not None and _LOGGED.get(symbol) != cands[-1][0]:
        _LOGGED[symbol] = cands[-1][0]
        a, line, d = st[-1]
        pd = st[-2][2] if len(st) > 1 else None
        log.info("ST %s %s close=%g atr=%.6g st=%.6g dir %s->%s signal=%s %s", symbol, cfg["timeframe"], cands[-1][4],
                 a, line, pd, d, sig["side"] if sig else "-", sig["reason"] if sig else "")
    return sig, cands, st
