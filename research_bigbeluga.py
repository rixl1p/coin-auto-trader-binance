"""Owner's request 2026-11-30: the two TradingView scripts by BigBeluga, ported as written (source read 2026-11-30):
  Volumatic VIDYA [BigBeluga]  trend: VIDYA(length 10, CMO momentum 20) then SMA15; bands = VIDYA +/- 2 x ATR(200);
                               close crossing over the upper band -> up trend, under the lower band -> down (state kept)
  Smooth Price Oscillator [BigBeluga]  osc = SuperSmoother(close, 20) - SuperSmoother(close, 40) (their formula, incl.
                               its cos(sqrt2 * step / period) term), / max stdev50 of the previous 49 bars, HMA30;
                               buy = osc < -1 and turns up, sell = osc > +1 and turns down (the script's signals)
Trades: long = VIDYA up trend + SPO buy, short = VIDYA down trend + SPO sell (VIDYA on 15m or 1h candles); SPO signals
alone for comparison. Closed 15m candles, entry at the next open, exits E1 (stop 1.5 / take 3 ATR14) or E2 (stop 2 +
trail 2 ATR), 24h limit, 0.14% cost (research_many.settle). Older ~134 days + recent 90 days (two halves).
Deviation: where the CMO is 0/0 (flat candles) Pine resets VIDYA to 0; here it keeps its value.
Usage: python research_bigbeluga.py > research_bigbeluga_out.txt (UTF-8)"""
import glob, json, math, os
from itertools import product
from multiprocessing import Pool

import numpy as np

import research_many as rm

EXITS = list(rm.EXITS.items())[:2]
VARIANTS = list(product(("15m", "1h", "없음"), ))  # VIDYA timeframe, or SPO alone


def vidya_trend(h, l, c, length=10, mom=20, dist=2.0):
    d = np.diff(c, prepend=np.nan)
    up, dn = rm.roll(np.where(d >= 0, d, 0.0), mom, np.sum), rm.roll(np.where(d >= 0, 0.0, -d), mom, np.sum)
    k = np.abs(up - dn) / np.where(up + dn == 0, np.nan, up + dn)
    a, v, raw = 2 / (length + 1), 0.0, np.zeros(len(c))
    for i in range(len(c)):
        if not np.isnan(k[i]):
            v = a * k[i] * c[i] + (1 - a * k[i]) * v
        raw[i] = v
    vid = rm.roll(raw, 15, np.mean)
    at = rm.atr(h, l, c, 200)
    hi, lo = vid + dist * at, vid - dist * at
    tr, state = np.zeros(len(c)), 0
    for i in range(1, len(c)):
        if c[i] > hi[i] and c[i - 1] <= hi[i - 1]:
            state = 1
        if c[i] < lo[i] and c[i - 1] >= lo[i - 1]:
            state = -1
        tr[i] = state
    return tr


def supersmoother(x, period):
    step = 2 * math.pi / period
    a1 = math.exp(-math.sqrt(2) * math.pi / period)
    c2 = 2 * a1 * math.cos(math.sqrt(2) * step / period)
    c3 = -a1 * a1
    c1 = 1 - c2 - c3
    s = np.array(x, dtype=float)
    for i in range(4, len(x)):
        s[i] = c1 * (x[i] + x[i - 1]) / 2 + c2 * s[i - 1] + c3 * s[i - 2]
    return s


def wma(x, n):
    w = np.arange(1, n + 1, dtype=float)
    return rm.roll(x, n, lambda win, axis: (win * w).sum(axis) / w.sum())


def spo_line(c):
    osc = supersmoother(c, 20) - supersmoother(c, 40)
    sd = rm.roll(osc, 50, np.std)  # Pine ta.stdev = population stdev
    norm = osc / rm.roll(rm.prev(sd), 49, np.max)
    norm = np.where(np.isfinite(norm), norm, np.nan)
    return wma(2 * wma(norm, 15) - wma(norm, 30), 5)  # HMA30 = WMA(2 WMA15 - WMA30, round(sqrt 30) = 5)


def spo(c, h=None):
    h = spo_line(c) if h is None else h
    p1, p2 = rm.prev(h), rm.prev(h, 2)
    return (h < -1) & (h > p1) & (p1 <= p2), (h > 1) & (p1 > h) & (p2 <= p1)


def coin(path):
    d = json.load(open(path))
    q = np.array(d["15m"][:-1], dtype=float)
    if len(q) < 800:
        return []
    x = {k: q[:, i] for k, i in (("t", 0), ("o", 1), ("h", 2), ("l", 3), ("c", 4))}
    c = x["c"]
    x["atr"] = rm.atr(x["h"], x["l"], c)
    buy, sell = spo(c)
    h1 = np.array(d["1h"][:-1], dtype=float)
    k1 = np.searchsorted(h1[:, 6], q[:, 6], "right") - 1
    trend = {"15m": vidya_trend(x["h"], x["l"], c),
             "1h": np.where(k1 >= 0, vidya_trend(h1[:, 2], h1[:, 3], h1[:, 4])[np.maximum(k1, 0)], 0),
             "없음": None}
    out = []
    for vi, (tf,) in enumerate(VARIANTS):
        tr = trend[tf]
        for s, sig in ((1, buy), (-1, sell)):
            m = sig if tr is None else sig & (tr == s)
            idx = np.nonzero(m & ~np.isnan(x["atr"]) & (np.arange(len(c)) >= 600))[0]  # VIDYA starts from 0: warm up
            for ei, (_, ex) in enumerate(EXITS):
                free = -1
                for i in idx:
                    if i < free:
                        continue
                    r = rm.settle(x, i, s, ex)
                    if r is None:
                        break
                    out.append((vi, s, ei, x["t"][i + 1], x["t"][r[1]], r[0]))
                    free = r[1] + 1
    return out


def load(tag):
    files = sorted(glob.glob(os.path.join(rm.CACHE, f"*_{tag}.json")))
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        return np.array([r for part in pool.map(coin, files) for r in part], dtype=float)


def main():
    O, R = load("old90"), load("90d")
    mid = np.median(R[:, 3])
    fmt = lambda p: f"{p[0]:5}건 승 {p[1]:3.0%} 평균 {p[2]:+.3f}% PF {p[3]:.2f}"
    rows = []
    for vi, (tf,) in enumerate(VARIANTS):
        for s in (1, -1):
            for ei, (en, _) in enumerate(EXITS):
                mo = (O[:, 0] == vi) & (O[:, 1] == s) & (O[:, 2] == ei)
                mr = (R[:, 0] == vi) & (R[:, 1] == s) & (R[:, 2] == ei)
                parts = [rm.stat(O[mo, 5]), rm.stat(R[mr & (R[:, 3] < mid), 5]), rm.stat(R[mr & (R[:, 3] >= mid), 5])]
                ok = all(p[0] >= 30 and p[2] > 0 and p[3] >= 1.1 for p in parts)
                name = (f"{'롱' if s > 0 else '숏'} " + (f"VIDYA {tf} {'상승' if s > 0 else '하락'}추세 + " if tf != "없음" else "")
                        + f"SPO {'매수' if s > 0 else '매도'} 신호 / {en}")
                rows.append((ok, min(p[2] for p in parts), name, parts,
                             rm.one_slot(O[mo][:, [3, 4, 5]]), rm.one_slot(R[mr][:, [3, 4, 5]])))
    rows.sort(key=lambda r: (not r[0], -r[1]))
    print(f"조합 {len(rows)}개 · 세 기간 모두 이익(PF 1.1+) {sum(r[0] for r in rows)}개\n")
    for ok, _, name, parts, so, sr in rows:
        print(f"{'✅' if ok else '  '} {name}\n   이전 {fmt(parts[0])} | 최근앞 {fmt(parts[1])} | 최근뒤 {fmt(parts[2])}\n"
              f"   한 번에 1포지션: 이전 {so[0]}건 합 {so[1]:+.1f}% MDD {so[2]:.1f}% | 최근 {sr[0]}건 합 {sr[1]:+.1f}% MDD {sr[2]:.1f}%")


if __name__ == "__main__":
    main()
