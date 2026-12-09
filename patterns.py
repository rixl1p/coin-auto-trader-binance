"""Pattern, divergence and price-action detectors for the pullback breakout (owner's request 2026-11-27: mix the
Pattern Atlas skill's detectors, chart divergence and our own price-action checks to raise the win rate).
Everything is measured in the trade's direction: shorts pass mirrored candles (long=False), so "bull" means "with
the trade". Research only (numpy); the one signal that went live is strategy.ema_stack.
- Pattern Atlas (kaigorodovtuskul/pattern-atlas, DETECTION.md): NR4 / NR7, inside / outside bar and its heuristic
  double bottom / top (pivots 2 bars each side, lows within 3.5%, 4-70 bars apart, neckline over 3% away, confirmed
  by a close beyond the neckline). Its gaps are skipped: futures trade 24/7.
- Divergence: regular / hidden RSI(14) and MACD(12,26,9) histogram divergence and OBV divergence at the last two
  pivot lows; bearish RSI divergence at pivot highs as a warning. The cloddsbot "divergence" skill is a
  spot-vs-Polymarket lag trade, so its idea lives on as BTC lead-lag (lead_lag below).
- Own: quiet pullback volume, EMA 9/21/50 stack, Bollinger squeeze, reversal candle at the dip, higher low."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows

REC = 12                 # a signal counts while its newest pivot / confirmation is at most this many bars old
DIV_GAP = (5, 60)        # bars between the two pivots a divergence compares
PIV = (3, 2)             # pivot = extreme of 3 bars left and 2 right, known 2 bars later
ATLAS_PIV, ATLAS_TOL, ATLAS_GAP, ATLAS_NECK, ATLAS_WAIT = (2, 2), 0.035, (4, 70), 0.03, 30
GROUP = {"db": "atlas", "dt": "atlas", "nr7": "atlas", "nr4": "atlas", "inside": "atlas", "outside": "atlas",
         "rsi_reg": "div", "rsi_hid": "div", "macd_reg": "div", "macd_hid": "div", "obv": "div", "rsi_bear": "div",
         "lead_lag": "div", "vol_dry": "own", "ema_stack": "own", "squeeze": "own", "rev_candle": "own", "hl": "own"}


def cols(rows, long=True):
    """Kline rows -> o, h, l, c, v arrays, mirrored for shorts (a short's 'low' is the negated high)."""
    a = np.asarray([r[1:6] for r in rows], dtype=float)
    o, h, l, c, v = a.T
    return (o, h, l, c, v) if long else (-o, -l, -h, -c, v)


def ema(x, n):
    k, out, e = 2 / (n + 1), [], None
    for v in x.tolist():
        e = v if e is None else v * k + e * (1 - k)
        out.append(e)
    return np.array(out)


def rsi(c, n=14):
    """Wilder RSI, seeded with the plain average of the first n changes."""
    out = np.full(len(c), np.nan)
    if len(c) <= n:
        return out
    d = np.diff(c)
    up, dn = np.maximum(d, 0).tolist(), np.maximum(-d, 0).tolist()
    au, ad = sum(up[:n]) / n, sum(dn[:n]) / n
    for i in range(n, len(d) + 1):
        if i > n:
            au, ad = (au * (n - 1) + up[i - 1]) / n, (ad * (n - 1) + dn[i - 1]) / n
        out[i] = 100 - 100 / (1 + au / ad) if ad else 100.0
    return out


def recent(flag, bars):
    """True where flag was True on this bar or the bars - 1 before."""
    cs = np.concatenate([[0], np.cumsum(flag)])
    i = np.arange(len(flag))
    return cs[i + 1] - cs[np.maximum(i + 1 - bars, 0)] > 0


def pivots(h, l, left, right):
    """lo[p] / hi[p]: bar p is the lowest low / highest high of the bars p-left..p+right (known at p+right)."""
    n, w = len(l), left + right + 1
    lo, hi = np.zeros(n, bool), np.zeros(n, bool)
    if n >= w:
        lo[left:n - right] = l[left:n - right] <= windows(l, w).min(axis=1)
        hi[left:n - right] = h[left:n - right] >= windows(h, w).max(axis=1)
    return lo, hi


def last_two(flags, right):
    """For each bar: (newest, previous) pivot index already known at that bar, -1 if none."""
    n, piv = len(flags), np.nonzero(flags)[0]
    if not len(piv):
        return np.full(n, -1), np.full(n, -1)
    k = np.searchsorted(piv + right, np.arange(n), side="right") - 1
    return np.where(k >= 0, piv[np.maximum(k, 0)], -1), np.where(k >= 1, piv[np.maximum(k - 1, 0)], -1)


def double_bottoms(h, l, c, lo):
    """Pattern Atlas heuristic double bottom: two pivot lows within 3.5% of each other, 4-70 bars apart, the highest
    high between them (neckline) more than 3% above the lower one, confirmed by the first close above the neckline
    (within 30 bars, before any low under the pattern; not before the second low is known). -> confirmation bars."""
    n, conf = len(c), np.zeros(len(c), bool)
    piv = np.nonzero(lo)[0]
    for b, pb in enumerate(piv):
        for pa in piv[:b][::-1]:
            if pb - pa > ATLAS_GAP[1]:
                break
            if pb - pa < ATLAS_GAP[0] or abs(l[pb] - l[pa]) > ATLAS_TOL * abs(l[pa]):
                continue
            base, neck = min(l[pa], l[pb]), h[pa:pb + 1].max()
            if neck - base <= ATLAS_NECK * abs(base):
                continue
            for m in range(pb + 1, min(pb + 1 + ATLAS_WAIT, n)):
                if l[m] < base:
                    break
                if c[m] > neck:
                    if max(m, pb + ATLAS_PIV[1]) < n:
                        conf[max(m, pb + ATLAS_PIV[1])] = True
                    break
    return conf


def tf_features(rows, long=True, double=True):
    """{signal name: bool per bar} for one timeframe, in the trade's direction (see the module notes)."""
    o, h, l, c, v = cols(rows, long)
    n = len(c)
    f = {}
    # --- Pattern Atlas
    if double:
        lo2, hi2 = pivots(h, l, *ATLAS_PIV)
        f["db"] = recent(double_bottoms(h, l, c, lo2), REC)
        f["dt"] = recent(double_bottoms(-l, -h, -c, hi2), REC)  # a top is a bottom of the flipped chart
    r = h - l
    nr7, nr4 = np.zeros(n, bool), np.zeros(n, bool)
    if n > 7:
        nr7[6:] = r[6:] < windows(r[:-1], 6).min(axis=1)
        nr4[3:] = r[3:] < windows(r[:-1], 3).min(axis=1)
    inside, outside = np.zeros(n, bool), np.zeros(n, bool)
    inside[1:] = (h[1:] < h[:-1]) & (l[1:] > l[:-1])
    outside[1:] = (h[1:] > h[:-1]) & (l[1:] < l[:-1]) & (c[1:] > o[1:])
    f.update(nr7=recent(nr7, 3), nr4=recent(nr4, 3), inside=recent(inside, 3), outside=recent(outside, 3))
    # --- divergence at the last two pivot lows (and highs for the bearish warning)
    lo, hi = pivots(h, l, *PIV)
    p1, p2 = last_two(lo, PIV[1])
    q1, q2 = last_two(hi, PIV[1])
    j = np.arange(n)
    ok = (p2 >= 0) & (j - p1 <= REC) & (p1 - p2 >= DIV_GAP[0]) & (p1 - p2 <= DIV_GAP[1])
    okh = (q2 >= 0) & (j - q1 <= REC) & (q1 - q2 >= DIV_GAP[0]) & (q1 - q2 <= DIV_GAP[1])
    s1, s2, t1, t2 = (np.maximum(x, 0) for x in (p1, p2, q1, q2))
    lower, higher = l[s1] < l[s2], l[s1] > l[s2]
    rs = rsi(c)
    m = ema(c, 12) - ema(c, 26)
    hist = m - ema(m, 9)
    obv = np.concatenate([[0.0], np.cumsum(np.sign(np.diff(c)) * v[1:])])
    f["rsi_reg"] = ok & lower & (rs[s1] > rs[s2])
    f["rsi_hid"] = ok & higher & (rs[s1] < rs[s2])
    f["macd_reg"] = ok & lower & (hist[s1] > hist[s2])
    f["macd_hid"] = ok & higher & (hist[s1] < hist[s2])
    f["obv"] = ok & (l[s1] <= l[s2]) & (obv[s1] > obv[s2])
    f["rsi_bear"] = okh & (h[t1] > h[t2]) & (rs[t1] < rs[t2])
    # --- own price action
    cs = np.concatenate([[0.0], np.cumsum(v)])
    vd = np.zeros(n, bool)
    if n > 30:
        jj = np.arange(29, n)
        vd[29:] = (cs[jj + 1] - cs[jj - 5]) / 6 < 0.8 * (cs[jj - 5] - cs[jj - 29]) / 24
    f["vol_dry"] = vd
    f["ema_stack"] = (ema(c, 9) > ema(c, 21)) & (ema(c, 21) > ema(c, 50))
    sq = np.zeros(n, bool)
    if n >= 119:
        width = windows(c, 20).std(axis=1)  # width[i] = bar i+19
        sq[118:] = width[99:] <= np.percentile(windows(width, 100), 25, axis=1)
    f["squeeze"] = sq
    body, lw, uw = np.abs(c - o), np.minimum(o, c) - l, h - np.maximum(o, c)
    engulf = np.zeros(n, bool)
    engulf[1:] = (c[1:] > o[1:]) & (c[:-1] < o[:-1]) & (c[1:] >= o[:-1]) & (o[1:] <= c[:-1])
    at_low = np.zeros(n, bool)
    if n >= 12:
        at_low[11:] = l[11:] <= windows(l, 12).min(axis=1)
    f["rev_candle"] = recent((engulf | ((lw >= 2 * body) & (uw <= body) & (lw > 0))) & at_low, 3)
    f["hl"] = (p2 >= 0) & (j - p1 <= REC) & higher
    return f


def lead_lag(btc_move, coin_move, side, x=0.15):
    """cloddsbot's idea on our market: BTC moved x%+ the trade's way over the last 15 min and this coin moved less."""
    s = 1 if side == "LONG" else -1
    return s * btc_move >= x and s * coin_move < s * btc_move
