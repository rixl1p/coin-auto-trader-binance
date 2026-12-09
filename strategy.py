"""Multi-timeframe entry rules. signal(k) -> ("LONG" | "SHORT", {"adx": ...}) or (None, "reason to wait").

k maps "4h", "1h", "15m", "5m", "1m" to Binance kline rows of CLOSED candles, oldest first.
Fuzzy chart terms are pinned down as follows (change the constants to tune):
  - 1H structure: the last two 1H swing lows are rising (higher low); for short the last two swing highs fall.
  - 15M pullback to support: a low in the last PULLBACK_BARS 15M candles came within ATR_ZONE x ATR of
    the 15M EMA 50, and the last 15M close has not broken ENTRY_BREAK_ZONE below it (mirror for short).
  - 5M trigger: the last 5M close is the first above the latest 5M swing high, on 1.5x volume, while price is still
    within MAX_CHASE_PCT of the pullback low.
"""
from indicators import adx, atr, ema, mfi, rsi, supertrend, swings

PULLBACK_BARS = 12      # 15M candles to look back for the touch of support/resistance
ATR_ZONE = 1.0          # support zone = EMA 50 +- this many 15M ATRs
# Early exit once a 15M close is this many ATRs beyond EMA 50. Replaying aoa's entries on BTC 5m, 1.5 beat 0.5 on
# win rate (69% vs 63% on 1,295 entries, 60% vs 51% on the 70 that pass every bot filter); losses get bigger.
EXIT_ATR_ZONE = 1.5
ENTRY_BREAK_ZONE = 0.5  # but never enter once a 15M close is this far beyond EMA 50
# 15M RSI: buy after a dip, not into strength. On aoa's BTC trades that passed the trend checks, "RSI <= 45 at
# some point in the last 8 bars and <= 60 now" won 83% (n=213) vs 81% (n=214) for "RSI <= 50 now", and it lets
# the 5M breakout lift RSI a bit before entry. Shorts mirror it (100 - RSI). A 15M volume rule showed no edge.
RSI_DIP, RSI_DIP_BARS, RSI_MAX_NOW = 50, 8, 65  # 50/65 beat 45/60 on 90 days x 80 coins (research.py)
# Calm coins + BTC 1h trend the same way + the hold exit: 699 trades, 85% win, +0.47% avg on 90 days x 80 coins,
# vs 58%, -0.06% for all setups with a 2% stop (research.py, 2026-11-27).
CALM_MAX_ATR_PCT = 100  # 15M ATR as % of price; owner lifted the 0.6% calm limit on 2026-11-27 (volatile coins allowed)
# MFI (volume-weighted RSI) as a second way in: "RSI dip OR MFI <= 30 in 8 bars and <= 70 now" kept the 84% win
# rate on aoa's trades and added entries (76 vs 68). No other oscillator beat RSI on both counts.
MFI_DIP, MFI_MAX_NOW = 30, 70
# aoa's clearest habit: he bought right after a move against him (last 1h candle <= -0.71%: 80% win on all 2,404
# trades; >= +0.74% with him: 66%). As a third way in: on bot-like setups 97 entries, 80% win, +0.59% avg
# vs 77, 83%, +0.54% without it.
H1_AGAINST_PCT = 0.5
SWING_5M = 2            # 5M swing high = highest of 2 candles each side
VOL_5M = 1.5            # 5M breakout candle volume vs 20-candle average
MAX_CHASE_PCT = 1.2     # skip if price is already this far from the dip extreme
STOP_BUFFER_PCT, STOP_BUFFER_ATR = 0.15, 0.25  # stop beyond the dip by the larger of 0.15% and 0.25 x 15m ATR
MIN_STOP_PCT, MAX_STOP_PCT = 0.6, 100  # floor vs fees/noise; the bot caps the top before liquidation instead
MIN_24H_MOVE = 0.01     # skip coins that moved under 1% in 24h: aoa's BTC trades lost money in such dead markets
MAX_1M_MOVE = 0.08     # skip coins with any 1M candle range over 8% in the last 15 minutes
# owner's choice (2026-11-28): take profit at 3 x 15M ATR instead of a fixed +1.5%. research_exits.py, one position:
# recent 90 days +38.3% vs +26.1%, older 103 days -8.0% vs +7.9% - better lately, worse before; both are paper-
# recorded on every signal (bot.record_exits) to keep comparing.
TP_ATR = 3.0
# owner's request (2026-11-27): leave out long-wick coins. research_wick.py, 90 days / 208 coins: the more 15M candles
# in 24h with a wick of 1+ ATR, the worse (+0.27% avg with 0-1 of them down to +0.05% with 5+, the top ~20%).
WICK_SPIKES_MAX = 4


def ohlcv(rows):
    return [[float(r[i]) for r in rows] for i in (1, 2, 3, 4, 5)]


def ema_stack(rows, long=True):
    """EMA 9 > 21 > 50 the trade's way (9 < 21 < 50 for shorts) at the last closed candle: the one signal of
    research_pattern.py (Pattern Atlas, divergence and own checks) that raised the win rate in every period."""
    c = [float(r[4]) for r in rows]
    e9, e21, e50 = (ema(c, n)[-1] for n in (9, 21, 50))
    if e50 is None:
        return False
    return e9 > e21 > e50 if long else e9 < e21 < e50


def wick_spikes(rows15, n=96):
    """How many of the last n closed 15M candles (24h) have a wick of at least one 15M ATR(14) at that candle
    (Wilder ATR seeded on the first true range, as research_wick.py measured it). Needs n + 14 candles."""
    o, h, l, c, _ = ohlcv(rows15)
    a, count = None, 0
    for i in range(1, len(c)):
        tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        a = tr if a is None else (a * 13 + tr) / 14
        if i >= len(c) - n and max(h[i] - max(o[i], c[i]), min(o[i], c[i]) - l[i]) >= a:
            count += 1
    return count


def _avg(xs):
    return sum(xs) / len(xs)


def signal(k, feats=None):
    """feats: optional dict, filled with the setup's features once trend, structure and pullback all pass."""
    o1, h1m, l1m, _, _ = ohlcv(k["1m"][-15:])
    if any((h - l) / o > MAX_1M_MOVE for o, h, l in zip(o1, h1m, l1m)):
        return None, "1m spike over 8%"

    _, _, _, c4, _ = ohlcv(k["4h"])
    e200_4 = ema(c4, 200)[-1]
    if e200_4 is None:
        return None, "not enough 4h history"
    long = c4[-1] > e200_4
    side, s = ("LONG", 1) if long else ("SHORT", -1)

    o1h, h1, l1, c1, _ = ohlcv(k["1h"])
    move = c1[-1] / c1[-25] - 1
    if abs(move) < MIN_24H_MOVE:
        return None, f"{side}: 24h move {move:.1%} too flat"
    # owner's choice (2026-11-28), for more entries: no 1h EMA50/200, 1h ADX or 1h swing-structure gate. Backtest
    # (one position, EMA stack + wick filter kept): 1.8 -> 2.3 entries/day; recent 90 days +30.0% -> +26.1% (worst
    # drawdown 19.0% -> 7.2%), older 103 days +0.3% -> +7.9% (15.0% -> 22.6%). ADX is still measured (take-profit).
    strength = adx(h1, l1, c1)

    # No 15M confirmation candle: in aoa's BTC trades, entries after a confirming candle at EMA50 were the
    # worst group (64% win), buying while the pullback was still on was the best (75%). The 5M breakout times it.
    _, h15, l15, c15, v15 = ohlcv(k["15m"])
    e50_15, a15, r15 = ema(c15, 50)[-1], atr(h15, l15, c15), rsi(c15)
    if long:
        touched = min(l15[-PULLBACK_BARS:]) <= e50_15 + ATR_ZONE * a15
    else:
        touched = max(h15[-PULLBACK_BARS:]) >= e50_15 - ATR_ZONE * a15
    if not touched:
        return None, f"{side}: no 15m {'pullback' if long else 'rally'} to EMA50"
    if broken(k["15m"], side, ENTRY_BREAK_ZONE):  # support already failing
        return None, f"{side}: 15m closed through EMA50 support zone"
    if a15 / c15[-1] * 100 >= CALM_MAX_ATR_PCT:
        return None, f"{side}: 15m ATR {a15 / c15[-1]:.1%} not calm"
    if "btc1h" in k and not btc_agrees(k["btc1h"], s):
        return None, f"{side}: BTC 1h trend disagrees"
    # 4H short-term trend too (EMA200 alone is ~33 days, so a coin falling for a day still read as "uptrend", like
    # the first live trade). research.py: against it 61-78% win, with it 68-85%, on every exit setting.
    if s * (c4[-1] - ema(c4, 20)[-1]) <= 0:
        return None, f"{side}: 4h close on the wrong side of 4h EMA20"

    # A "setup": trend, structure and pullback all fine. The rest is timing; feats records it for the learner.
    d = rsi_dir(c15, long)
    m = [x if long else 100 - x for x in (mfi(h15[:len(c15) - q], l15[:len(c15) - q], c15[:len(c15) - q],
                                              v15[:len(c15) - q]) for q in range(RSI_DIP_BARS))]  # newest first
    # 5M swing breakout (the trigger the hold-mode research measured) plus a chase cap: the first live trade
    # entered 2.6% above the pullback low, so entries that far from the dip are now skipped.
    t = trigger(k["5m"], l15, h15, long, a15, k.get("1m") if k.get("mid_candle") else None)
    chase, fresh, vol1, prior = t["chase"], t["fresh"], t["vol"], t["prior"]
    h1move = s * (c1[-1] / o1h[-1] - 1) * 100  # last closed 1h candle, + = with the trade
    if feats is not None:
        feats.update(side=side, adx=round(strength, 1), move24=round(abs(move) * 100, 2), rsi=round(d[0], 1),
                     rsi_min=round(min(d), 1), mfi=round(m[0], 1), mfi_min=round(min(m), 1),
                     breakout=fresh, vol5=round(vol1, 2), h1move=round(h1move, 2), chase=round(chase, 2),
                     st1h=supertrend(h1, l1, c1) == s)  # tracked only: a filter candidate from aoa's data
    # owner's choice: altcoins (k["alt"]) skip this RSI/MFI timing band; BTC and ETH keep it
    if (not k.get("alt") and not (min(d) <= RSI_DIP and d[0] <= RSI_MAX_NOW)
            and not (min(m) <= MFI_DIP and m[0] <= MFI_MAX_NOW) and h1move > -H1_AGAINST_PCT):
        return None, f"{side}: 15m RSI {r15:.0f} / MFI {m[0] if long else 100 - m[0]:.0f} out of band"
    if chase > MAX_CHASE_PCT:
        return None, f"{side}: already {chase:.1f}% off the dip, too late"
    if prior is None:
        return None, f"{side}: no 5m swing level"
    if not fresh:
        return None, f"{side}: no fresh 5m close {'above' if long else 'below'} {prior:g}"
    if vol1 < VOL_5M:
        return None, f"{side}: 5m breakout volume low"
    return side, {"adx": strength, "stop_pct": t["stop_pct"], "atr_pct": a15 / c15[-1] * 100,
                  "tp_pct": round(TP_ATR * a15 / c15[-1] * 100, 3)}


def btc_agrees(btc1h, s):
    """BTC 1h EMA50 vs EMA200 points the trade's way (s = 1 long, -1 short): alts mostly follow BTC."""
    c = ohlcv(btc1h)[3]
    return s * (ema(c, 50)[-1] - ema(c, 200)[-1]) > 0


def trigger(rows5, l15, h15, long, atr15=0.0, rows1m=None):
    """5M entry trigger near the pullback extreme (mirror for short).
    prior: latest 5M swing high (None if none); fresh: the last 5M close is the first above it; vol: that candle's
    volume vs the 20 before; chase: % price already ran from the dip; stop_pct: distance to just beyond the dip
    (the chart's own invalidation point: below it the pullback failed), buffered by 0.25 x 15m ATR."""
    s = 1 if long else -1
    _, h5, l5, c5, v5 = ohlcv(rows5)
    if rows1m is None:  # classic: the breakout is the last closed 5m candle itself
        sh5, sl5 = swings(h5[:-1], l5[:-1], SWING_5M)
        price, before = c5[-1], c5[-2]
        vol = v5[-1] / _avg(v5[-21:-1])
        dip = min(min(l15[-PULLBACK_BARS:]), min(l5[-6:])) if long else max(max(h15[-PULLBACK_BARS:]), max(h5[-6:]))
    else:  # mid-candle: a 1m close breaks the level from the closed 5m candles, up to 4 minutes sooner
        sh5, sl5 = swings(h5, l5, SWING_5M)
        _, hm, lm, cm, vm = ohlcv(rows1m)
        price, before = cm[-1], cm[-2]
        bucket = rows1m[-1][0] // 300_000  # the 1m candles of the 5m period the last 1m candle belongs to
        part = [float(r[5]) for r in rows1m if r[0] // 300_000 == bucket]
        vol = sum(part) / (_avg(v5[-20:]) * len(part) / 5)  # volume so far vs a normal 5m candle's pace
        dip = (min(min(l15[-PULLBACK_BARS:]), min(l5[-6:]), min(lm[-6:])) if long
               else max(max(h15[-PULLBACK_BARS:]), max(h5[-6:]), max(hm[-6:])))
    pivots = sh5 if long else sl5
    prior = pivots[-1][1] if pivots else None
    stop = dip - s * max(dip * STOP_BUFFER_PCT / 100, STOP_BUFFER_ATR * atr15)  # just beyond the dip
    return {"chase": s * (price / dip - 1) * 100, "prior": prior, "vol": vol,
            "fresh": prior is not None and s * (price - prior) > 0 >= s * (before - prior),
            "stop_pct": round(min(max(s * (price / stop - 1) * 100, MIN_STOP_PCT), MAX_STOP_PCT), 2)}


def rsi_dir(c15, long):
    """15M RSI of the last RSI_DIP_BARS bars in trade direction (short: 100 - RSI), newest first."""
    return [x if long else 100 - x for x in (rsi(c15[:len(c15) - q]) for q in range(RSI_DIP_BARS))]


def dipped(c15, long):
    """15M RSI (trade direction) touched RSI_DIP within RSI_DIP_BARS bars and is not above RSI_MAX_NOW now."""
    d = rsi_dir(c15, long)
    return min(d) <= RSI_DIP and d[0] <= RSI_MAX_NOW


def fading(k5, side):
    """True when the last closed 5M candle closes on the wrong side of the 5M EMA 20: the short-term push is over."""
    c = ohlcv(k5)[3]
    e20 = ema(c, 20)[-1]
    return c[-1] < e20 if side == "LONG" else c[-1] > e20


def strength(k1h):
    _, h, l, c, _ = ohlcv(k1h)
    return adx(h, l, c)


def broken(k15, side, zone_atr=EXIT_ATR_ZONE):
    """True when the last closed 15M candle ends beyond the support (resistance) zone we entered on: exit early."""
    _, h, l, c, _ = ohlcv(k15)
    zone = zone_atr * atr(h, l, c)
    e50 = ema(c, 50)[-1]
    return c[-1] < e50 - zone if side == "LONG" else c[-1] > e50 + zone
