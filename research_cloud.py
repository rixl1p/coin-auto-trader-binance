"""Owner's idea (2026-11-28): enter on Ichimoku cloud + Bollinger + ADX + ATR alone, stop on an indicator (not a %),
tested on 5m / 15m / 1h / 4h. Long (short mirrored):
- cloud: close above the cloud (span A / B displaced 26) and the cloud is green (A > B)
- trigger: close breaks above the upper Bollinger band (20, 2) for the first time
- options: band squeeze in the last 5 bars (width in the lowest 20% of 60 bars), ADX >= 20 and rising, ATR >= floor
- stop: kijun / Bollinger middle / entry - 1.5 ATR (must be on the right side, <= 4% = the bot's 15x safety stop)
- take-profit: 2 ATR / 3 ATR / 2x the stop distance; time limit 24h (4h candles: 24 candles)
Settled on the same candles (stop first), entry at the signal close, 0.14% cost, one position at a time per setting.
Recent 90 days and an older 103 days; a setting counts only if it makes money in both.
Usage: python research_cloud.py > out.txt   (UTF-8)"""
import glob, json, os
from itertools import product
from multiprocessing import Pool

import numpy as np

from research_grid import CACHE
from research_mom import adx_s, atr_s

COST = 0.14
TFS = {"5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
ATR_FLOOR = {"5m": 0.15, "15m": 0.3, "1h": 0.6, "4h": 1.2}  # % of price
STOPS, TPS = ("기준선", "볼린저 중간선", "ATR 1.5배"), ("ATR 2배", "ATR 3배", "손절폭 2배")


def arr(x):
    return np.array([v if v is not None else np.nan for v in x], dtype=float)


def mid(h, l, n):
    out = np.full(len(h), np.nan)
    for i in range(n - 1, len(h)):
        out[i] = (h[i - n + 1:i + 1].max() + l[i - n + 1:i + 1].min()) / 2
    return out


def tf_events(rows, tf):
    """Signals on one timeframe: rows [t, side, squeeze, adx, adx_rise, atr%, nets x9, holds(ms) x9]."""
    if len(rows) < 200:
        return []
    T, o, h, l, c = (np.array([r[i] for r in rows], dtype=float) for i in (6, 1, 2, 3, 4))
    n = len(c)
    tenkan, kijun = mid(h, l, 9), mid(h, l, 26)
    a_raw, b_raw = (tenkan + kijun) / 2, mid(h, l, 52)
    span_a, span_b = np.full(n, np.nan), np.full(n, np.nan)
    span_a[26:], span_b[26:] = a_raw[:-26], b_raw[:-26]
    sma = np.array([c[max(0, i - 19):i + 1].mean() for i in range(n)])
    sd = np.array([c[max(0, i - 19):i + 1].std() for i in range(n)])
    up, dn, width = sma + 2 * sd, sma - 2 * sd, 4 * sd / sma
    adx, atr = arr(adx_s(list(h), list(l), list(c))), arr(atr_s(list(h), list(l), list(c)))
    cap = max(int(86_400_000 / TFS[tf]), 24)
    out = []
    for i in range(140, n - 2):
        for s in (1, -1):
            top, bot = max(span_a[i], span_b[i]), min(span_a[i], span_b[i])
            if np.isnan(top) or np.isnan(adx[i]) or np.isnan(atr[i]):
                continue
            cloud = (c[i] > top and span_a[i] > span_b[i]) if s > 0 else (c[i] < bot and span_a[i] < span_b[i])
            band, band_prev = (up[i], up[i - 1]) if s > 0 else (dn[i], dn[i - 1])
            if not cloud or not (s * (c[i] - band) > 0 >= s * (c[i - 1] - band_prev)):
                continue
            squeeze = width[i - 5:i + 1].min() <= np.percentile(width[i - 60:i + 1], 20)
            px, a = c[i], atr[i]
            nets, holds = [], []
            for stop_px in (kijun[i], sma[i], px - s * 1.5 * a):
                dist = s * (px - stop_px) / px * 100
                for tp in (px + s * 2 * a, px + s * 3 * a, px + s * 2 * dist / 100 * px):
                    if not 0.1 <= dist <= 4.0:
                        nets.append(np.nan); holds.append(np.nan)
                        continue
                    r = None
                    for j in range(i + 1, min(i + 1 + cap, n)):
                        bad, good = (l[j], h[j]) if s > 0 else (h[j], l[j])
                        if s * (bad - stop_px) <= 0:
                            r = (-dist - COST, j - i); break
                        if s * (good - tp) >= 0:
                            r = (s * (tp / px - 1) * 100 - COST, j - i); break
                    if r is None:
                        j = min(i + cap, n - 1)
                        r = (s * (c[j] / px - 1) * 100 - COST, j - i)
                    nets.append(r[0]); holds.append(r[1] * TFS[tf])
            out.append([T[i], s, float(squeeze), adx[i], float(adx[i] > adx[i - 3]), a / px * 100, *nets, *holds])
    return out


def coin(job):
    path, ci = job
    d = json.load(open(path))
    out = []
    for k, tf in enumerate(TFS):
        out += [[r[0], ci, k, *r[1:]] for r in tf_events(d.get(tf, [])[:-1], tf)]
    return out


def load(tag):
    path = os.path.join(CACHE, f"cloud_{tag}.npy")
    if not os.path.exists(path):
        files = sorted(glob.glob(os.path.join(CACHE, f"*_{tag}.json")))
        with Pool(max(1, os.cpu_count() - 1)) as pool:
            parts = pool.map(coin, [(f, i) for i, f in enumerate(files)])
        np.save(path, np.array([r for p in parts for r in p], dtype=float))
    return np.load(path)


def one_slot(e, mk, v):
    idx = np.nonzero(mk & ~np.isnan(e[:, 8 + v]))[0]
    order = idx[np.lexsort((e[idx, 1], e[idx, 0]))]
    free, nets = 0.0, []
    for i in order:
        if e[i, 0] < free:
            continue
        nets.append(e[i, 8 + v])
        free = e[i, 0] + e[i, 17 + v]
    a = np.array(nets)
    if not len(a):
        return None
    cum = np.cumsum(a)
    pf = a[a > 0].sum() / -a[a <= 0].sum() if (a <= 0).any() else 99
    return {"n": len(a), "win": (a > 0).mean(), "mean": a.mean(), "total": a.sum(), "pf": pf,
            "mdd": (np.maximum.accumulate(cum) - cum).max()}


def main():
    data = {"최근90일": load("90d"), "이전103일": load("old90")}
    days = {k: (e[:, 0].max() - e[:, 0].min()) / 86_400_000 for k, e in data.items()}
    results = []
    for (k, tf), sq, rise, atrf, (si, st), (ti, tp) in product(enumerate(TFS), (0, 1), (0, 1), (0, 1),
                                                                enumerate(STOPS), enumerate(TPS)):
        rs = {}
        for p, e in data.items():
            mk = (e[:, 2] == k) & (e[:, 5] >= 20)
            if sq:
                mk &= e[:, 4] > 0
            if rise:
                mk &= e[:, 6] > 0
            if atrf:
                mk &= e[:, 7] >= ATR_FLOOR[tf]
            rs[p] = one_slot(e, mk, si * 3 + ti)
        if all(rs.values()):
            results.append(((tf, sq, rise, atrf, st, tp), rs))
    ok = [r for r in results if all(x["total"] > 0 and x["pf"] > 1.1 and x["n"] / days[p] >= 0.3
                                    for p, x in r[1].items())]
    print(f"설정 {len(results)}개 시험, 두 기간 모두 흑자(PF>1.1, 하루 0.3건+): {len(ok)}개\n")
    ok.sort(key=lambda r: -min(x["total"] / days[p] for p, x in r[1].items()))
    fmt = lambda x, p: (f"{x['n'] / days[p]:.1f}/일 승률 {x['win']:.0%} 평균 {x['mean']:+.3f}% 합계 {x['total']:+.1f}% "
                        f"PF {x['pf']:.2f} MDD {x['mdd']:.1f}%")
    for (tf, sq, rise, atrf, st, tp), rs in ok[:15]:
        print(f"* {tf} | 스퀴즈 {'필수' if sq else '-'} | ADX 상승 {'필수' if rise else '-'} | ATR 필터 {'켬' if atrf else '-'} | "
              f"손절 {st} | 익절 {tp}")
        for p, x in rs.items():
            print(f"    {p:6} {fmt(x, p)}")
    print("\n시간봉별 최고 (두 기간 중 나쁜 쪽 기준)")
    for tf in TFS:
        best = max((r for r in results if r[0][0] == tf), key=lambda r: min(x["total"] for x in r[1].values()))
        print(f"  {tf}: {best[0]} -> " + " | ".join(f"{p} {fmt(x, p)}" for p, x in best[1].items()))


if __name__ == "__main__":
    main()
