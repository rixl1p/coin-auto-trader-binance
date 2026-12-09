"""Popular TradingView indicators (built-ins and the most used community scripts), numpy, for research_tv.py
(owner 2026-11-30: "bring every TradingView indicator and find the best combinations").
setups(x) -> {name: (long bool array, short bool array)}; features(x) -> {name: (array, kind)} where kind says how the
search sees it from a trade's side: "signed" (x side), "side100" (100 - x for shorts), "raw" (as is).
x: research_many-style dict with o h l c v atr e50 rsi (15m closed candles)."""
import numpy as np

import research_many as rm

cross_up, prev, roll, ema = rm.cross_up, rm.prev, rm.roll, rm.ema


def sma(x, n):
    return roll(x, n, np.mean)


def linreg(y, n):
    """Pine ta.linreg(y, n, 0): the least-squares line's value at the newest bar of each window."""
    t = np.arange(n, dtype=float)
    tm, tv = t.mean(), ((t - t.mean()) ** 2).sum()
    return roll(y, n, lambda w, axis: w.mean(axis) + ((w - w.mean(axis, keepdims=True)) * (t - tm)).sum(axis) / tv * (n - 1 - tm))


def wma(x, n):
    w = np.arange(1, n + 1, dtype=float)
    return roll(x, n, lambda win, axis: (win * w).sum(axis) / w.sum())


def hma(x, n):
    return wma(2 * wma(x, n // 2) - wma(x, n), int(round(np.sqrt(n))))


def flips(d):
    return (d == 1) & (prev(d) == -1), (d == -1) & (prev(d) == 1)


def ut_bot(c, atr10, key=1.0):
    """UT Bot Alerts (QuantNomad): ATR trailing stop; +1 while close is above it."""
    stop, d = np.full(len(c), np.nan), np.zeros(len(c))
    for i in range(1, len(c)):
        n = key * atr10[i]
        if np.isnan(n):
            continue
        p = stop[i - 1] if not np.isnan(stop[i - 1]) else c[i]
        if c[i] > p and c[i - 1] > p:
            stop[i] = max(p, c[i] - n)
        elif c[i] < p and c[i - 1] < p:
            stop[i] = min(p, c[i] + n)
        else:
            stop[i] = c[i] - n if c[i] > p else c[i] + n
        d[i] = 1 if c[i] > stop[i] else -1
    return d


def psar(h, l, start=0.02, inc=0.02, mx=0.2):
    d, sar, ep, af = np.zeros(len(h)), l[0], h[0], start
    up = True
    for i in range(1, len(h)):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < sar:
                up, sar, ep, af = False, ep, l[i], start
            elif h[i] > ep:
                ep, af = h[i], min(af + inc, mx)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > sar:
                up, sar, ep, af = True, ep, h[i], start
            elif l[i] < ep:
                ep, af = l[i], min(af + inc, mx)
        d[i] = 1 if up else -1
    return d


def qqe(rsi, sf=5, f=4.236):
    """QQE (RSI 14, smoothing 5, factor 4.236): trend +1 / -1 from the RSI MA crossing its ATR-of-RSI bands."""
    rm_ = ema(np.nan_to_num(rsi, nan=50.0), sf)
    dar = ema(ema(np.abs(rm_ - prev(rm_)), 27), 27) * f
    lb, sb, tr = np.nan, np.nan, np.zeros(len(rsi))
    for i in range(1, len(rsi)):
        if np.isnan(dar[i]):
            continue
        nl, ns = rm_[i] - dar[i], rm_[i] + dar[i]
        plb, psb = lb, sb
        lb = max(plb, nl) if not np.isnan(plb) and rm_[i - 1] > plb and rm_[i] > plb else nl
        sb = min(psb, ns) if not np.isnan(psb) and rm_[i - 1] < psb and rm_[i] < psb else ns
        if not np.isnan(psb) and rm_[i] > psb >= rm_[i - 1]:
            tr[i] = 1
        elif not np.isnan(plb) and rm_[i] < plb <= rm_[i - 1]:
            tr[i] = -1
        else:
            tr[i] = tr[i - 1]
    return tr


def chandelier(h, l, c, atr22, m=3.0):
    d, ls, ss = np.zeros(len(c)), np.nan, np.nan
    hh, ll = roll(h, 22, np.max), roll(l, 22, np.min)
    for i in range(1, len(c)):
        if np.isnan(atr22[i]) or np.isnan(hh[i]):
            continue
        nl, ns = hh[i] - m * atr22[i], ll[i] + m * atr22[i]
        ls = max(nl, ls) if not np.isnan(ls) and c[i - 1] > ls else nl
        ss = min(ns, ss) if not np.isnan(ss) and c[i - 1] < ss else ns
        d[i] = 1 if c[i] > ss else -1 if c[i] < ls else d[i - 1] or 1
    return d


def heikin(o, h, l, c):
    hc = (o + h + l + c) / 4
    ho = np.empty(len(c))
    ho[0] = (o[0] + c[0]) / 2
    for i in range(1, len(c)):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2
    return np.where(hc > ho, 1, -1)


def ssl(h, l, c, n=10):
    sh, sl_ = sma(h, n), sma(l, n)
    d = np.zeros(len(c))
    for i in range(1, len(c)):
        d[i] = 1 if c[i] > sh[i] else -1 if c[i] < sl_[i] else d[i - 1]
    return d


def aroon(h, l, n=25):
    up = roll(h, n + 1, lambda w, axis: np.argmax(w, axis)) / n * 100
    dn = roll(l, n + 1, lambda w, axis: np.argmin(w, axis)) / n * 100
    return up, dn


def compute(x):
    """Every indicator once per coin; cached in x["_tv"]."""
    if "_tv" in x:
        return x["_tv"]
    o, h, l, c, v, A = x["o"], x["h"], x["l"], x["c"], x["v"], x["atr"]
    tp = (h + l + c) / 3
    tr = np.maximum(h - l, np.maximum(abs(h - prev(c)), abs(l - prev(c))))
    m20, sd20 = sma(c, 20), roll(c, 20, np.std)
    kc = 1.5 * sma(tr, 20)
    sqz = ((m20 - 2 * sd20) > (m20 - kc)) & ((m20 + 2 * sd20) < (m20 + kc))
    mom = linreg(c - ((roll(h, 20, np.max) + roll(l, 20, np.min)) / 2 + m20) / 2, 20)
    esa = ema(tp, 10)
    dd = ema(np.abs(tp - esa), 10)
    wt1 = ema((tp - esa) / np.where(dd == 0, np.nan, 0.015 * dd), 21)
    wt2 = sma(wt1, 4)
    md = roll(tp, 20, lambda w, axis: np.abs(w - w.mean(axis, keepdims=True)).mean(axis))
    cci = (tp - sma(tp, 20)) / np.where(md == 0, np.nan, 0.015 * md)
    mf = tp * v
    pos_, neg_ = roll(np.where(tp > prev(tp), mf, 0.0), 14, np.sum), roll(np.where(tp < prev(tp), mf, 0.0), 14, np.sum)
    mfi = 100 - 100 / (1 + pos_ / np.where(neg_ == 0, 1e-12, neg_))
    au, ad = aroon(h, l)
    hm = hma(c, 55)
    mfm = ((c - l) - (h - c)) / np.where(h - l == 0, np.nan, h - l)
    cmf = roll(np.nan_to_num(mfm) * v, 20, np.sum) / np.maximum(roll(v, 20, np.sum), 1e-12)
    obv = np.cumsum(np.sign(np.diff(c, prepend=c[0])) * v)
    hh14, ll14 = roll(h, 14, np.max), roll(l, 14, np.min)
    hl2 = (h + l) / 2
    macd = ema(c, 12) - ema(c, 26)
    x["_tv"] = t = {
        "sqz": sqz, "mom": mom, "wt1": wt1, "wt2": wt2, "cci": cci, "mfi": mfi, "aup": au, "adn": ad, "hma": hm,
        "ut": ut_bot(c, rm.atr(h, l, c, 10)), "psar": psar(h, l), "qqe": qqe(x["rsi"]),
        "chand": chandelier(h, l, c, rm.atr(h, l, c, 22)), "ha": heikin(o, h, l, c), "ssl": ssl(h, l, c),
        "cmf": cmf, "obv": np.where(obv > ema(obv, 20), 1, -1),
        "willr": (c - ll14) / np.maximum(hh14 - ll14, 1e-12) * 100,
        "chop": 100 * np.log10(roll(tr, 14, np.sum) / np.maximum(hh14 - ll14, 1e-12)) / np.log10(14),
        "ao": (sma(hl2, 5) - sma(hl2, 34)) / A, "roc": c / prev(c, 12) * 100 - 100,
        "macdh": (macd - ema(macd, 9)) / A, "bbp": (c - (m20 - 2 * sd20)) / np.maximum(4 * sd20, 1e-12) * 100,
        "hmas": np.sign(hm - prev(hm)),
    }
    return t


def setups(x):
    t, c, h, l, e50 = compute(x), x["c"], x["h"], x["l"], x["e50"]
    S = {}
    rel = prev(t["sqz"].astype(float)) == 1
    S["TV Squeeze Momentum 해제"] = (rel & ~t["sqz"] & (t["mom"] > 0) & (t["mom"] > prev(t["mom"])),
                                 rel & ~t["sqz"] & (t["mom"] < 0) & (t["mom"] < prev(t["mom"])))
    S["TV WaveTrend 과매도/과매수 교차"] = (cross_up(t["wt1"], t["wt2"]) & (t["wt1"] < -53),
                                     cross_up(t["wt2"], t["wt1"]) & (t["wt1"] > 53))
    S["TV UT Bot 신호"] = flips(t["ut"])
    S["TV QQE 추세 전환"] = flips(t["qqe"])
    n = np.full(len(c), 100.0)
    S["TV CCI ±100 되돌림"] = (cross_up(t["cci"], -n), cross_up(n, t["cci"]))
    S["TV MFI 20/80 되돌림"] = (cross_up(t["mfi"], np.full(len(c), 20.0)), cross_up(np.full(len(c), 80.0), t["mfi"]))
    S["TV Aroon 교차"] = (cross_up(t["aup"], t["adn"]), cross_up(t["adn"], t["aup"]))
    S["TV Donchian 55 돌파 (터틀)"] = ((c > roll(prev(h), 55, np.max)) & (prev(c) <= prev(roll(prev(h), 55, np.max))),
                                   (c < roll(prev(l), 55, np.min)) & (prev(c) >= prev(roll(prev(l), 55, np.min))))
    S["TV Hull MA 55 방향 전환"] = flips(t["hmas"])
    S["TV Parabolic SAR 전환"] = flips(t["psar"])
    S["TV Chandelier Exit 전환"] = flips(t["chand"])
    hu, hd = flips(t["ha"])
    S["TV 하이킨아시 색 전환 + EMA50"] = (hu & (c > e50), hd & (c < e50))
    S["TV SSL 채널 교차"] = flips(t["ssl"])
    return S


KIND = {"cci": "signed", "mfi": "side100", "cmf": "signed", "obv": "signed", "aroon": "signed", "willr": "side100",
        "chop": "raw", "sqz": "raw", "wt1": "signed", "hmas": "signed", "ao": "signed", "roc": "signed",
        "macdh": "signed", "bbp": "side100", "ut": "signed", "psar": "signed", "qqe": "signed", "ha": "signed",
        "ssl": "signed"}
TREND = {"obv", "hmas", "ut", "psar", "qqe", "ha", "ssl"}  # +1 / -1 states


def features(x):
    t = compute(x)
    t["aroon"] = t["aup"] - t["adn"]
    return {k: (t[k].astype(float), KIND[k]) for k in KIND}


def seen(val, kind, s):
    return val * s if kind == "signed" else val if kind == "raw" or s > 0 else 100 - val
