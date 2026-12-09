"""Owner's request (2026-11-30): pull in well-known public strategies (TradingView community scripts, the 'AI' ones
too) and keep what wins. Each is coded from its public definition, entered at the close of the bar it fires on:
- Supertrend(10,3) flip (KivancOzbilgic), also with an EMA200 trend filter; UT Bot (key 1, ATR 10)
- Squeeze Momentum (LazyBear): Bollinger back out of the Keltner channel, momentum sign = side
- Chandelier Exit (22, 3) flip; WaveTrend (LazyBear) cross under -53 / over 53; Connors RSI-2 (SMA200, 10 / 90)
- Donchian 20 breakout (Turtle); MACD(12,26,9) cross with EMA200 filter
- 'Machine Learning: Lorentzian Classification' (jdehorty), simplified: 8 nearest past bars by Lorentzian distance on
  RSI14 / WaveTrend / CCI20 / ADX20 / RSI9, each labelled by its next 4 bars; enter when 6+ of 8 agree (1h only)
Exits as in tgquant backtest: stop 1.5 x ATR14, take-profit 1 / 2 / 3 x the stop, 48 bars, stop first, 0.14% cost,
one trade at a time per coin. history_cache: 208 coins, the older 136 days and the recent 90 days. The take-profit
is picked on the older period only; a setting counts when it makes money in BOTH periods.
Usage: python research_external.py > out.txt   (UTF-8)"""
import glob, json, os, sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tgquant"))
from tgquant.backtest import TP_R, context, ema, metrics, recent, roll, shift, simulate, wilder  # noqa: E402

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache")
TFS = {"5m": 300_000, "15m": 900_000, "1h": 3_600_000}


def supertrend(x, n=10, m=3.0):
    h, l, c, a = x["h"], x["l"], x["c"], wilder(np.maximum(x["h"] - x["l"], 1e-12), n)
    d, up, dn, out = 1, 0.0, 0.0, np.zeros(len(c))
    for i in range(1, len(c)):
        if np.isnan(a[i]):
            continue
        mid = (h[i] + l[i]) / 2
        bu, bl = mid + m * a[i], mid - m * a[i]
        up = bu if bu < up or c[i - 1] > up or up == 0 else up
        dn = bl if bl > dn or c[i - 1] < dn else dn
        d = 1 if c[i] > up else -1 if c[i] < dn else d
        out[i] = d
    return out


def ut_bot(x, key=1.0, n=10):
    c, a = x["c"], x["a10"]
    stop, out = c[0], np.zeros(len(c))
    for i in range(1, len(c)):
        if np.isnan(a[i]):
            continue
        loss = key * a[i]
        if c[i] > stop and c[i - 1] > stop:
            stop = max(stop, c[i] - loss)
        elif c[i] < stop and c[i - 1] < stop:
            stop = min(stop, c[i] + loss)
        else:
            stop = c[i] - loss if c[i] > stop else c[i] + loss
        out[i] = 1 if c[i] > stop else -1
    return out


def chandelier(x, n=22, m=3.0):
    h, l, c, a = x["h"], x["l"], x["c"], x["a22"]
    hh, ll = roll(h, n, np.max), roll(l, n, np.min)
    ls, ss, d, out = -np.inf, np.inf, 1, np.zeros(len(c))
    for i in range(1, len(c)):
        if np.isnan(a[i]) or np.isnan(hh[i]):
            continue
        nls, nss = hh[i] - m * a[i], ll[i] + m * a[i]
        ls = max(nls, ls) if c[i - 1] > ls else nls
        ss = min(nss, ss) if c[i - 1] < ss else nss
        d = 1 if c[i] > ss else -1 if c[i] < ls else d
        out[i] = d
    return out


def linreg_end(y, n):
    """Value at the last point of the least-squares line over the last n values (Pine linreg(y, n, 0))."""
    out = np.full(len(y), np.nan)
    if len(y) < n:
        return out
    w = np.lib.stride_tricks.sliding_window_view(y, n)
    t = np.arange(n) - (n - 1) / 2
    slope = (w * t).sum(1) / (t * t).sum()
    out[n - 1:] = w.mean(1) + slope * (n - 1) / 2
    return out


def wavetrend(x):
    ap = (x["h"] + x["l"] + x["c"]) / 3
    esa = ema(ap, 10)
    d = ema(np.nan_to_num(abs(ap - esa)), 10)
    with np.errstate(invalid="ignore", divide="ignore"):
        ci = (ap - esa) / (0.015 * d)
    wt1 = ema(np.nan_to_num(ci), 21)
    return wt1, roll(np.nan_to_num(wt1), 4, np.mean)


def rsi(c, n):
    dd = np.diff(c, prepend=c[0])
    g, l_ = wilder(np.maximum(dd, 0), n), wilder(np.maximum(-dd, 0), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(l_ == 0, 100.0, 100 - 100 / (1 + g / l_))


def adx(x, n=20):
    h, l, c = x["h"], x["l"], x["c"]
    up, dn = np.diff(h, prepend=h[0]), -np.diff(l, prepend=l[0])
    pdm, mdm = np.where((up > dn) & (up > 0), up, 0), np.where((dn > up) & (dn > 0), dn, 0)
    tr = np.maximum(h - l, np.maximum(abs(h - shift(c, 1)), abs(l - shift(c, 1))))
    atr_, pdi, mdi = wilder(np.nan_to_num(tr), n), wilder(pdm, n), wilder(mdm, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        dx = 100 * abs(pdi - mdi) / (pdi + mdi)
    return wilder(np.nan_to_num(dx), n)


def lorentzian(x, k=8, look=2000, step=4, horizon=4):
    """Prediction in -k..k per bar from the k nearest earlier bars (only bars whose 4-bar outcome is already known)."""
    c = x["c"]
    tp = (x["h"] + x["l"] + c) / 3
    cci = (tp - roll(tp, 20, np.mean)) / (0.015 * roll(tp, 20, lambda w, axis: np.mean(abs(w - w.mean(axis, keepdims=True)), axis)))
    wt1, _ = wavetrend(x)
    f = np.column_stack([rsi(c, 14) / 100, np.tanh(wt1 / 100), np.tanh(cci / 200), adx(x) / 100, rsi(c, 9) / 100])
    label = np.sign(np.concatenate([c[horizon:], [np.nan] * horizon]) - c)  # next 4 bars; used only once known
    out = np.zeros(len(c))
    ok = ~np.isnan(f).any(1)
    for i in range(300, len(c)):
        if not ok[i]:
            continue
        js = np.arange(max(0, i - look), i - horizon + 1, step)  # outcome of j known by bar i: j + horizon <= i
        js = js[ok[js]]
        if len(js) < k:
            continue
        dist = np.log1p(abs(f[js] - f[i])).sum(1)
        out[i] = label[js[np.argpartition(dist, k)[:k]]].sum()
    return out


def fresh(b):
    return b & ~np.concatenate([[False], b[:-1]])


def flips(d, s):
    return fresh(d == s) & (shift(d, 1) == -s)


def ig_rules(x, tf):
    """Rules from Instagram/YouTube trading videos (owner's request 2026-12-03)."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    o, h, l, c, t = x["o"], x["h"], x["l"], x["c"], x["t"]
    out = {}
    body = np.abs(c - o)
    rng = np.maximum(h - l, 1e-12)
    # Box theory (The Rumers): previous UTC day's high/low box; only buy at the bottom quarter, sell at the top quarter,
    # on a long-wick rejection candle (wick > 2 x body)
    day = t // 86_400_000
    days = np.unique(day)
    dh = {d: h[day == d].max() for d in days}
    dl = {d: l[day == d].min() for d in days}
    ph = np.array([dh.get(d - 1, np.nan) for d in day])
    pl = np.array([dl.get(d - 1, np.nan) for d in day])
    pos = (c - pl) / np.maximum(ph - pl, 1e-12)
    lw, uw = np.minimum(o, c) - l, h - np.maximum(o, c)
    out["IG 박스 이론 (전일 고저 + 꼬리)"] = ((pos < 0.25) & (lw > 2 * body) & (lw > 0.5 * rng),
                                       (pos > 0.75) & (uw > 2 * body) & (uw > 0.5 * rng))
    # --- YouTube rules (owner's request 2026-12-03), entered at the close of the signal bar like the rest
    e12, e26, e45, e50, e150, e200 = (ema(c, n) for n in (12, 26, 45, 50, 150, 200))
    cup = lambda a, b: (a > b) & (shift(a, 1) <= shift(b, 1))
    m1 = ema(c, 12) - ema(c, 26)
    s1 = ema(np.nan_to_num(m1), 9)
    ll14, hh14 = roll(l, 14, np.min), roll(h, 14, np.max)
    sk = ema(np.nan_to_num((c - ll14) / np.maximum(hh14 - ll14, 1e-12) * 100), 3)  # stochastic %K (3-smoothed)
    sd = ema(np.nan_to_num(sk), 3)
    sk, sd = np.nan_to_num(sk), np.nan_to_num(sd)
    r14 = np.nan_to_num(rsi(c, 14), nan=50.0)
    rl, rh = roll(r14, 14, np.min), roll(r14, 14, np.max)
    srk = ema(np.nan_to_num((r14 - rl) / np.maximum(rh - rl, 1e-12)), 3)
    srd = ema(np.nan_to_num(srk), 3)
    tp = (h + l + c) / 3
    mf = tp * x["v"]
    pos_mf = roll(np.where(tp > shift(tp, 1), mf, 0.0), 14, np.sum)
    neg_mf = roll(np.where(tp < shift(tp, 1), mf, 0.0), 14, np.sum)
    mfi = 100 - 100 / (1 + pos_mf / np.maximum(neg_mf, 1e-12))
    hist = m1 - s1
    # EMA 50/200 trend, pullback touching EMA50, then a bar closing back with the trend (Macxr4jOJJQ)
    out["IG EMA50 눌림 (50>200)"] = (fresh((e50 > e200) & (shift(l, 1) <= shift(e50, 1)) & (c > e50) & (c > o)),
                                   fresh((e50 < e200) & (shift(h, 1) >= shift(e50, 1)) & (c < e50) & (c < o)))
    # EMA45 side + rising/falling over 13 bars + MACD(14,17,4) cross on the same bar (rGSH33A26RI, 2h -> run on 1h)
    m2 = ema(c, 14) - ema(c, 17)
    s2 = ema(np.nan_to_num(m2), 4)
    out["IG EMA45 + MACD(14,17,4)"] = ((c > e45) & (e45 > shift(e45, 13)) & cup(m2, s2),
                                      (c < e45) & (e45 < shift(e45, 13)) & cup(s2, m2))
    # Korean 1m video: above EMA200, EMA12 crosses EMA26, StochRSI K>D, MACD golden cross, all on one bar (tz4FLB7MeEo)
    out["IG 4조건 (EMA200·12/26·StochRSI·MACD)"] = ((c > e200) & cup(e12, e26) & (srk > srd) & (m1 > s1),
                                                 (c < e200) & cup(e26, e12) & (srk < srd) & (m1 < s1))
    # MACD histogram side + MFI extreme (Ql6xQPRzfSY)
    out["IG MACD 히스토 + MFI 20/80"] = (fresh((hist > 0) & (mfi <= 20)), fresh((hist < 0) & (mfi >= 80)))
    # EMA50 vs EMA150 trend, stochastic cross in the extreme zone, then close through EMA50 (WaYwPTFSKw4)
    st_x_dn = recent(cup(sd, sk) & (sk > 80), 10)
    st_x_up = recent(cup(sk, sd) & (sk < 20), 10)
    out["IG EMA50/150 + 스토캐스틱"] = (fresh((e50 > e150) & st_x_up & (c > e50) & (shift(c, 1) <= shift(e50, 1))),
                                     fresh((e50 < e150) & st_x_dn & (c < e50) & (shift(c, 1) >= shift(e50, 1))))
    # MACD cross on the far side of zero (HWhTbBFUO3Y, rf_EQvubKlk)
    out["IG MACD 0선 아래 골든크로스"] = (cup(m1, s1) & (m1 < 0), cup(s1, m1) & (m1 > 0))
    if tf == "5m":
        # first 4h candle of the New York day as the range, 5m close outside it (O5eC5lY7ZXY)
        from datetime import datetime as _dt
        from zoneinfo import ZoneInfo as _Z
        nyz = _Z("America/New_York")
        dts = [_dt.fromtimestamp(v / 1000, nyz) for v in t]
        nd = np.array([d.toordinal() for d in dts])
        nh = np.array([d.hour for d in dts])
        lo4, sh4 = np.zeros(len(c), bool), np.zeros(len(c), bool)
        for dday in np.unique(nd):
            idx = np.nonzero(nd == dday)[0]
            first = idx[nh[idx] < 4]
            rest = idx[nh[idx] >= 4]
            if len(first) < 40 or not len(rest):
                continue
            top, bot = h[first].max(), l[first].min()
            for j in rest:
                if c[j] > top:
                    lo4[j] = True
                    break
                if c[j] < bot:
                    sh4[j] = True
                    break
        out["IG 뉴욕 첫 4시간 레인지 돌파"] = (lo4, sh4)
    if tf == "15m":
        # NY 13:00 opening range (Erick Jablonski / 'school run'): high/low of the 13:00 and 13:15 NY candles,
        # first 15m close above -> long, below -> short, same NY day; skip when the range is wider than 2 x ATR
        ny = ZoneInfo("America/New_York")
        hm = np.array([(lambda d: d.hour * 60 + d.minute)(datetime.fromtimestamp(v / 1000, ny)) for v in t])
        nyday = np.array([datetime.fromtimestamp(v / 1000, ny).toordinal() for v in t])
        lo_sig, sh_sig = np.zeros(len(c), bool), np.zeros(len(c), bool)
        for i in np.nonzero(hm == 13 * 60)[0]:
            if i + 2 >= len(c) or nyday[i + 1] != nyday[i]:
                continue
            top, bot = max(h[i], h[i + 1]), min(l[i], l[i + 1])
            if top - bot > 2 * x["a"][i + 1]:
                continue
            j = i + 2
            while j < len(c) and nyday[j] == nyday[i]:
                if c[j] > top:
                    lo_sig[j] = True
                    break
                if c[j] < bot:
                    sh_sig[j] = True
                    break
                j += 1
        out["IG 뉴욕 13시 레인지 돌파"] = (lo_sig, sh_sig)
    return out


def ft_rules(x, tf):
    """Entry rules of the freqtrade public strategy collections (freqtrade-strategies, freqtrade-strategies-that-work),
    re-written from reading their source - none of that code is run (owner 2026-12-03). Each rule runs on its own
    timeframe (1m ones on 5m, 4h ones on 1h); shorts are the mirror image where the rule is symmetric.
    NostalgiaForInfinity X8 (69k lines, hundreds of conditions) is not re-written."""
    o, h, l, c, v = x["o"], x["h"], x["l"], x["c"], x["v"]
    z = np.nan_to_num
    E = lambda a, n: ema(z(a, nan=a[~np.isnan(a)][0] if (~np.isnan(a)).any() else 0.0), n)
    cup = lambda a, b: (a > b) & (shift(a, 1) <= shift(b, 1))
    r14 = rsi(c, 14)
    m20, sd20 = roll(c, 20, np.mean), roll(c, 20, np.std)
    bbl, bbu = m20 - 2 * sd20, m20 + 2 * sd20
    tp = (h + l + c) / 3
    md = roll(tp, 20, lambda w, axis: np.mean(abs(w - w.mean(axis, keepdims=True)), axis))
    cci20 = (tp - roll(tp, 20, np.mean)) / (0.015 * md)
    md14 = roll(tp, 14, lambda w, axis: np.mean(abs(w - w.mean(axis, keepdims=True)), axis))
    cci14 = (tp - roll(tp, 14, np.mean)) / (0.015 * md14)
    up_mf = roll(np.where(tp > shift(tp, 1), tp * v, 0.0), 14, np.sum)
    dn_mf = roll(np.where(tp < shift(tp, 1), tp * v, 0.0), 14, np.sum)
    with np.errstate(divide="ignore", invalid="ignore"):
        mfi = 100 - 100 / (1 + up_mf / dn_mf)
    d = np.diff(c, prepend=c[0])
    cmo = 100 * roll(np.maximum(d, 0) - 0, 14, np.sum) / roll(abs(d), 14, np.sum) * 2 - 100
    # DI / ADX (14)
    upm, dnm = np.diff(h, prepend=h[0]), -np.diff(l, prepend=l[0])
    pdm, mdm = np.where((upm > dnm) & (upm > 0), upm, 0), np.where((dnm > upm) & (dnm > 0), dnm, 0)
    tr = np.maximum(h - l, np.maximum(abs(h - shift(c, 1)), abs(l - shift(c, 1))))
    atr14 = wilder(z(tr), 14)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi, mdi = 100 * wilder(pdm, 14) / atr14, 100 * wilder(mdm, 14) / atr14
        dx = 100 * abs(pdi - mdi) / (pdi + mdi)
    adx14 = wilder(z(dx), 14)
    ll14, hh14 = roll(l, 14, np.min), roll(h, 14, np.max)
    fastk = (c - roll(l, 5, np.min)) / np.maximum(roll(h, 5, np.max) - roll(l, 5, np.min), 1e-12) * 100
    fastd = roll(z(fastk), 3, np.mean)
    slowk = roll(z((c - ll14) / np.maximum(hh14 - ll14, 1e-12) * 100), 3, np.mean)
    e9, e20, e21, e50, e100, e200 = (E(c, n) for n in (9, 20, 21, 50, 100, 200))
    e1, e2 = E(c, 9), E(e9, 9)
    tema = 3 * e9 - 3 * E(e9, 9) + E(E(e9, 9), 9)
    macd = E(c, 12) - E(c, 26)
    sig = E(macd, 9)
    out = {}
    if tf == "1h":
        mom = c - shift(c, 14)
        out["FT ADXMomentum"] = (fresh((adx14 > 25) & (mom > 0) & (pdi > 25) & (pdi > mdi)),
                                 fresh((adx14 > 25) & (mom < 0) & (mdi > 25) & (mdi > pdi)))
        ao = roll((h + l) / 2, 5, np.mean) - roll((h + l) / 2, 34, np.mean)
        out["FT AwesomeMacd"] = ((macd > 0) & (ao > 0) & (shift(ao, 1) < 0), (macd < 0) & (ao < 0) & (shift(ao, 1) > 0))
        out["FT BbandRsi"] = (fresh((r14 < 30) & (c < bbl)), fresh((r14 > 70) & (c > bbu)))
        out["FT DoubleEMACross+EMA200"] = (cup(e9, e21) & (l > e200), cup(e21, e9) & (h < e200))
        out["FT MACDCross+EMA100"] = ((macd < 0) & cup(macd, sig) & (l > e100), (macd > 0) & cup(sig, macd) & (h < e100))
        out["FT RSI15 회복+EMA100"] = (cup(r14, np.full(len(c), 15.0)) & (l > e100), cup(np.full(len(c), 85.0), r14) & (h < e100))
        e5, e10 = E(c, 5), E(c, 10)
        out["FT hlhb (RSI50+EMA5/10+ADX)"] = (cup(r14, np.full(len(c), 50.0)) & cup(e5, e10) & (adx14 > 25),
                                             cup(np.full(len(c), 50.0), r14) & cup(e10, e5) & (adx14 > 25))
        chg = c - shift(c, 1)
        out["FT VolatilitySystem"] = (fresh(chg > shift(atr14, 1)), fresh(-chg > shift(atr14, 1)))
        out["FT FSample (RSI30+TEMA)"] = (cup(r14, np.full(len(c), 30.0)) & (tema <= m20) & (tema > shift(tema, 1)),
                                         cup(r14, np.full(len(c), 70.0)) & (tema > m20) & (tema < shift(tema, 1)))
        e800 = E(c, 800)
        out["FT EMA800 돌파"] = (cup(c, e800), cup(e800, c))
        # TD sequential: 9+ closes below the close 4 bars earlier, then a low under the prior two lows
        dn_cnt, up_cnt = np.zeros(len(c)), np.zeros(len(c))
        for i in range(4, len(c)):
            dn_cnt[i] = dn_cnt[i - 1] + 1 if c[i] < c[i - 4] else 0
            up_cnt[i] = up_cnt[i - 1] + 1 if c[i] > c[i - 4] else 0
        out["FT TD Sequential 9"] = (fresh((dn_cnt > 8) & (l < shift(l, 1)) & (l < shift(l, 2))),
                                     fresh((up_cnt > 8) & (h > shift(h, 1)) & (h > shift(h, 2))))
    if tf == "15m":
        out["FT CMCWinner (CCI·MFI·CMO)"] = (fresh((shift(cci14, 1) < -100) & (shift(mfi, 1) < 20) & (shift(cmo, 1) < -50)),
                                            fresh((shift(cci14, 1) > 100) & (shift(mfi, 1) > 80) & (shift(cmo, 1) > 50)))
        out["FT SwingHighToSky (CCI·RSI 과매도)"] = (fresh((cci20 < -175) & (r14 < 30)), fresh((cci20 > 175) & (r14 > 70)))
    if tf == "5m":
        v30 = shift(roll(v, 30, np.mean), 1)
        out["FT ClucMay72018"] = (fresh((c < e100) & (c < 0.985 * bbl) & (v < 20 * v30)),
                                  fresh((c > e100) & (c > 1.015 * bbu) & (v < 20 * v30)))
        m40, sd40 = roll(c, 40, np.mean), roll(c, 40, np.std)
        lower, upper = m40 - 2 * sd40, m40 + 2 * sd40
        bbdelta = abs(m40 - lower)
        closedelta = abs(c - shift(c, 1))
        tail, head = abs(c - l), abs(h - c)
        out["FT BinHV45"] = ((bbdelta > c * 0.008) & (closedelta > c * 0.0175) & (tail < bbdelta * 0.25)
                             & (c < shift(lower, 1)) & (c <= shift(c, 1)),
                             (bbdelta > c * 0.008) & (closedelta > c * 0.0175) & (head < bbdelta * 0.25)
                             & (c > shift(upper, 1)) & (c >= shift(c, 1)))
        sma200 = roll(c, 200, np.mean)
        adx = adx14
        out["FT Quickie (ADX30+TEMA)"] = (fresh((adx > 30) & (tema < m20) & (tema > shift(tema, 1)) & (sma200 > c)),
                                          fresh((adx > 30) & (tema > m20) & (tema < shift(tema, 1)) & (sma200 < c)))
        out["FT SmoothOperator (CCI-200·RSI·MFI)"] = (fresh((l < m20) & (cci20 < -200) & (r14 < 30) & (mfi < 30)),
                                                     fresh((h > m20) & (cci20 > 200) & (r14 > 70) & (mfi > 70)))
        body = abs(c - o)
        hammer = (np.minimum(o, c) - l > 2 * body) & (h - np.maximum(o, c) < body)
        star = (h - np.maximum(o, c) > 2 * body) & (np.minimum(o, c) - l < body)
        out["FT Strategy002 (RSI·Stoch·BB·망치)"] = ((r14 < 30) & (slowk < 20) & (bbl > c) & hammer,
                                                   (r14 > 70) & (slowk > 80) & (bbu < c) & star)
        sma40 = roll(c, 40, np.mean)
        rr = 0.1 * (r14 - 50)
        with np.errstate(over="ignore", invalid="ignore"):
            fisher = (np.exp(2 * rr) - 1) / (np.exp(2 * rr) + 1)
        e5, e10 = E(c, 5), E(c, 10)
        out["FT Strategy003"] = (fresh((r14 < 28) & (r14 > 0) & (c < sma40) & (fisher < -0.94) & (mfi < 16)
                                       & ((e50 > e100) | cup(e5, e10)) & (fastd > fastk)),
                                 fresh((r14 > 72) & (c > sma40) & (fisher > 0.94) & (mfi > 84)
                                       & ((e50 < e100) | cup(e10, e5)) & (fastd < fastk)))
        out["FT Strategy004 (ADX·CCI·Stoch)"] = (
            (adx14 > 50) & (cci20 < -100) & (shift(fastk, 1) < 20) & (shift(fastd, 1) < 20) & cup(fastk, fastd),
            (adx14 > 50) & (cci20 > 100) & (shift(fastk, 1) > 80) & (shift(fastd, 1) > 80) & cup(fastd, fastk))
        ha_c = (o + h + l + c) / 4
        ha_o = np.empty(len(c))
        ha_o[0] = (o[0] + c[0]) / 2
        for i in range(1, len(c)):
            ha_o[i] = (ha_o[i - 1] + ha_c[i - 1]) / 2
        out["FT Strategy001 (EMA20/50+HA)"] = (cup(e20, e50) & (ha_c > e20) & (ha_o < ha_c),
                                              cup(e50, e20) & (ha_c < e20) & (ha_o > ha_c))
    return out


def strategies_of(x, tf):
    c = x["c"]
    e200 = ema(c, 200)
    st, ut, ch = supertrend(x), ut_bot(x), chandelier(x)
    bb_mid, bb_sd = roll(c, 20, np.mean), roll(c, 20, np.std)
    tr = np.maximum(x["h"] - x["l"], np.maximum(abs(x["h"] - shift(c, 1)), abs(x["l"] - shift(c, 1))))
    kc = 1.5 * roll(np.nan_to_num(tr), 20, np.mean)
    sq_on = (bb_mid - 2 * bb_sd > bb_mid - kc) & (bb_mid + 2 * bb_sd < bb_mid + kc)
    mom = linreg_end(c - ((roll(x["h"], 20, np.max) + roll(x["l"], 20, np.min)) / 2 + bb_mid) / 2, 20)
    release = np.concatenate([[False], sq_on[:-1]]) & ~sq_on
    wt1, wt2 = wavetrend(x)
    cross_up, cross_dn = (wt1 > wt2) & (shift(wt1, 1) <= shift(wt2, 1)), (wt1 < wt2) & (shift(wt1, 1) >= shift(wt2, 1))
    r2, sma200 = rsi(c, 2), roll(c, 200, np.mean)
    macd = ema(c, 12) - ema(c, 26)
    sig = ema(np.nan_to_num(macd), 9)
    m_up, m_dn = (macd > sig) & (shift(macd, 1) <= shift(sig, 1)), (macd < sig) & (shift(macd, 1) >= shift(sig, 1))
    hi20, lo20 = shift(roll(x["h"], 20, np.max), 1), shift(roll(x["l"], 20, np.min), 1)
    with np.errstate(invalid="ignore"):
        out = {
            "Supertrend 전환": (flips(st, 1), flips(st, -1)),
            "Supertrend 전환 + EMA200": (flips(st, 1) & (c > e200), flips(st, -1) & (c < e200)),
            "UT Bot": (flips(ut, 1), flips(ut, -1)),
            "Squeeze Momentum": (release & (mom > 0), release & (mom < 0)),
            "Chandelier Exit 전환": (flips(ch, 1), flips(ch, -1)),
            "WaveTrend 과매도·과매수 교차": (cross_up & (wt1 < -53), cross_dn & (wt1 > 53)),
            "RSI-2 (Connors)": (fresh((c > sma200) & (r2 < 10)), fresh((c < sma200) & (r2 > 90))),
            "Donchian 20 돌파": (fresh(c > hi20), fresh(c < lo20)),
            "MACD 교차 + EMA200": (m_up & (c > e200), m_dn & (c < e200)),
            # Zarattini & Aziz 2023 "VWAP: the Holy Grail for day trading" (from matfinog's reel): side flips on the
            # close crossing the day's VWAP (UTC day here)
            "VWAP 교차 (Zarattini)": (fresh(c > x["vwap"]), fresh(c < x["vwap"])),
        }
        out.update(ig_rules(x, tf))
        out.update(ft_rules(x, tf))
        if len(sys.argv) > 1:  # optional name filter: python research_external.py VWAP
            out = {k: v for k, v in out.items() if sys.argv[1] in k}
        if tf == "1h":
            p = lorentzian(x)
            out["Lorentzian kNN (AI)"] = (fresh(p >= 6), fresh(p <= -6))
    return out


def coin(path):
    sym = os.path.basename(path).split("_")[0]
    new, old = json.load(open(path)), json.load(open(os.path.join(CACHE, f"{sym}_old90.json")))
    res = defaultdict(list)
    for tf, ms_ in TFS.items():
        if not old.get(tf) or not new.get(tf):
            continue
        b = old[tf][-1][0] + ms_  # start of the recent 90 days
        rows = {r[0]: r for r in old[tf] + new[tf]}
        rows = [rows[t] for t in sorted(rows)]
        x = context([(r[0], r[1], r[2], r[3], r[4], r[5], r[5] / 2) for r in rows])
        x["a10"], x["a22"] = wilder(np.nan_to_num(np.maximum(x["h"] - x["l"], 0)), 10), x["a"]
        warm = 250
        for name, (lo_sig, sh_sig) in strategies_of(x, tf).items():
            for s, sig in ((1, lo_sig), (-1, sh_sig)):
                idx = [i for i in np.nonzero(np.nan_to_num(sig).astype(bool))[0] if i >= warm]
                for r in TP_R:
                    for t, net, *_ in simulate(x, idx, s, r):
                        res[(name, tf, s, r)].append((t, net, t >= b))
    return sym, dict(res)


def main():
    paths = sorted(glob.glob(os.path.join(CACHE, "*_90d.json")))
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        parts = pool.map(coin, paths)
    allr = defaultdict(list)
    for _, res in parts:
        for k, v in res.items():
            allr[k] += [(t, net, rec, ) for t, net, rec in v]
    print(f"코인 {len(paths)}개, 이전 136일에서 익절 배수를 고르고 최근 90일에 그대로 적용. 0.14% 비용 포함\n")
    rows = []
    for name, tf, s in sorted({k[:3] for k in allr}):
        old = {r: [(t, n) for t, n, rec in allr[(name, tf, s, r)] if not rec] for r in TP_R}
        pick = max(TP_R, key=lambda r: sum(n for _, n in old[r]))
        o = metrics([(t, n, 0, 0, 0) for t, n in old[pick]])
        n_ = metrics([(t, n, 0, 0, 0) for t, n, rec in allr[(name, tf, s, pick)] if rec])
        rows.append((name, tf, s, pick, o, n_))
    rows.sort(key=lambda r: -min(r[4].get("mean", -9), r[5].get("mean", -9)))
    for name, tf, s, pick, o, n_ in rows:
        f = lambda m: (f"{m['n']:5}건 승률 {m['win']:.0%} 거래당 {m['mean']:+.3f}% PF {m['pf']:.2f}" if m.get("n") else "0건")
        both = o.get("n") and n_.get("n") and o["mean"] > 0 and n_["mean"] > 0
        print(f"{'✅' if both else '  '} {name:28} {tf:3} {'롱' if s > 0 else '숏'} 익절 {pick:g}R | 이전 {f(o)} | 최근 {f(n_)}")


if __name__ == "__main__":
    main()
