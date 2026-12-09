"""Owner's question (2026-11-28, TAUSDT manual short): can the bot short when Supertrend(10,3) turns down, like the
owner did on the 5m chart (run-up, top, Supertrend flips down, MACD crossing down)? Entry at the close where the 5m
(or 15m) Supertrend flips down, with optional filters; exits: stop at the Supertrend line + 2R / 3R take-profit, or
ride until Supertrend flips back up, or the short engine's 1.5 x 15m ATR + 2R. Settled on 5m candles (stop first),
24h limit, 0.14% cost, one position at a time across all coins (the bot's one slot). history_cache (refresh_data.py):
the latest 90 days, the 136 days before, and the last 30 days of the recent window on their own.
Usage: python research_supertrend.py > out.txt   (UTF-8)"""
import glob, json, os
from itertools import product
from multiprocessing import Pool

import numpy as np

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache")
COST, CAP = 0.14, 288
FILTERS = {"없음": (), "24h 저점 대비 +3% 이상 오른 뒤": ("run3",), "+6% 이상 오른 뒤": ("run6",),
           "MACD 하락 교차 상태": ("macd",), "15분봉 ST도 하락": ("st15",), "1시간봉 ST도 하락": ("st1h",),
           "+3% 후 + MACD": ("run3", "macd"), "+3% 후 + 15분봉 ST": ("run3", "st15"), "MACD + 15분봉 ST": ("macd", "st15"),
           "+3% 후 + MACD + 15분봉 ST": ("run3", "macd", "st15"), "1시간봉 ST + MACD": ("st1h", "macd"),
           "+6% 후 + MACD": ("run6", "macd")}
EXITS = ["손절 ST선 / 익절 2R", "손절 ST선 / 익절 3R", "손절 ST선 / ST 다시 상승 전환 때 청산", "손절 ATR 1.5배 / 익절 2R"]
COLS = ["t", "coin", "sig_tf", "run24", "macd", "st15", "st1h"]


def supertrend(h, l, c, n=10, mult=3.0):
    """(direction +1/-1, line) per bar: TradingView-style Supertrend with Wilder ATR."""
    tr = np.maximum(h - l, np.maximum(abs(h - np.roll(c, 1)), abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr = np.empty(len(c))
    atr[0] = tr[0]
    for i in range(1, len(c)):
        atr[i] = (atr[i - 1] * (n - 1) + tr[i]) / n
    mid = (h + l) / 2
    bu, bl = mid + mult * atr, mid - mult * atr
    fu, fl, d, line = bu.copy(), bl.copy(), np.ones(len(c)), np.empty(len(c))
    for i in range(1, len(c)):
        fu[i] = bu[i] if bu[i] < fu[i - 1] or c[i - 1] > fu[i - 1] else fu[i - 1]
        fl[i] = bl[i] if bl[i] > fl[i - 1] or c[i - 1] < fl[i - 1] else fl[i - 1]
        d[i] = 1 if c[i] > fu[i - 1] else -1 if c[i] < fl[i - 1] else d[i - 1]
    line = np.where(d < 0, fu, fl)
    d[:n * 3] = 0  # warm-up
    return d, line


def ema(x, n):
    out, k = np.empty(len(x)), 2 / (n + 1)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = x[i] * k + out[i - 1] * (1 - k)
    return out


def wilder_atr(h, l, c, n=14):
    tr = np.maximum(h - l, np.maximum(abs(h - np.roll(c, 1)), abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    a = np.empty(len(c))
    a[0] = tr[0]
    for i in range(1, len(c)):
        a[i] = (a[i - 1] * (n - 1) + tr[i]) / n
    return a


def settle(h, l, c, d5, t, stop, take, ride=False):
    """Short from close t -> (net %, bars) or None when data ends."""
    px = c[t]
    for j in range(t + 1, min(t + 1 + CAP, len(c))):
        if h[j] >= stop:
            return (px / stop - 1) * 100 - COST, j - t
        if take is not None and l[j] <= take:
            return (px / take - 1) * 100 - COST, j - t
        if (ride and d5[j] > 0) or j == t + CAP:
            return (px / c[j] - 1) * 100 - COST, j - t
    return None


def coin(job):
    path, ci = job
    d = json.load(open(path))
    col = lambda tf, k: np.array([r[k] for r in d[tf][:-1]], dtype=float)
    T5, h5, l5, c5 = (col("5m", k) for k in (6, 2, 3, 4))
    T15, h15, l15, c15 = (col("15m", k) for k in (6, 2, 3, 4))
    T1, h1, l1, c1 = (col("1h", k) for k in (6, 2, 3, 4))
    if len(c5) < 600 or len(c15) < 100 or len(c1) < 60:
        return []
    d5, line5 = supertrend(h5, l5, c5)
    d15, line15 = supertrend(h15, l15, c15)
    d1, _ = supertrend(h1, l1, c1)
    a15 = wilder_atr(h15, l15, c15)
    dif = ema(c5, 12) - ema(c5, 26)
    dea = ema(dif, 9)
    low24 = np.array([l5[max(0, i - 288):i + 1].min() for i in range(len(c5))])
    i15 = np.searchsorted(T15, T5, "right") - 1  # last 15m candle closed by this 5m close
    i1 = np.searchsorted(T1, T5, "right") - 1
    idx15 = {int(x): k for k, x in enumerate(T15)}
    out = []
    for t in range(300, len(c5) - 1):
        for sig_tf in (5, 15):
            if sig_tf == 5:
                flip, stop_line = d5[t] < 0 < d5[t - 1], line5[t]
            else:
                k = idx15.get(int(T5[t]))
                if k is None or k < 1:
                    continue
                flip, stop_line = d15[k] < 0 < d15[k - 1], line15[k]
            if not flip or i15[t] < 20 or i1[t] < 30:
                continue
            px = c5[t]
            dist = (stop_line / px - 1) * 100
            a = a15[i15[t]]
            nets = []
            for e in range(4):
                if e < 3:
                    if not 0.2 <= dist <= 4.0:
                        nets.append(None)
                        continue
                    stop = stop_line
                    take = None if e == 2 else px * (1 - (2 if e == 0 else 3) * dist / 100)
                else:
                    stop, take = px + 1.5 * a, px - 3.0 * a
                    if not 0.2 <= (stop / px - 1) * 100 <= 4.0:
                        nets.append(None)
                        continue
                nets.append(settle(h5, l5, c5, d5, t, stop, take, ride=(e == 2)))
            if all(x is None for x in nets):
                continue
            out.append([T5[t], ci, sig_tf, (px / low24[t] - 1) * 100, float(dif[t] < dea[t]), float(d15[i15[t]] < 0),
                        float(d1[i1[t]] < 0)] + [x[0] if x else np.nan for x in nets] +
                       [x[1] if x else np.nan for x in nets])
    return out


def load(tag):
    path = os.path.join(CACHE, f"supertrend_{tag}.npy")
    if not os.path.exists(path):
        files = sorted(glob.glob(os.path.join(CACHE, f"*_{tag}.json")))
        with Pool(max(1, os.cpu_count() - 1)) as pool:
            parts = pool.map(coin, [(f, i) for i, f in enumerate(files)])
        np.save(path, np.array([r for p in parts for r in p], dtype=float))
    return np.load(path)


def one_slot(e, mk, k):
    net, hold = e[:, len(COLS) + k], e[:, len(COLS) + 4 + k]
    idx = np.nonzero(mk & ~np.isnan(net))[0]
    order = idx[np.lexsort((e[idx, 1], e[idx, 0]))]
    free, nets = 0.0, []
    for i in order:
        if e[i, 0] < free:
            continue
        nets.append(net[i])
        free = e[i, 0] + hold[i] * 300_000
    a = np.array(nets)
    if not len(a):
        return None
    cum = np.cumsum(a)
    return {"n": len(a), "win": (a > 0).mean(), "mean": a.mean(), "total": a.sum(),
            "pf": a[a > 0].sum() / -a[a <= 0].sum() if (a <= 0).any() else 99,
            "mdd": (np.maximum.accumulate(cum) - cum).max()}


def main():
    rec, old = load("90d"), load("old90")
    last30 = rec[rec[:, 0] >= rec[:, 0].max() - 30 * 86_400_000]
    sets = {"최근90일": rec, "최근30일": last30, "이전136일": old}
    days = {k: max(1.0, (e[:, 0].max() - e[:, 0].min()) / 86_400_000) for k, e in sets.items()}
    rows = []
    for sig_tf, (fname, fs), k in product((5, 15), FILTERS.items(), range(4)):
        rs = {}
        for p, e in sets.items():
            mk = e[:, 2] == sig_tf
            if "run3" in fs:
                mk &= e[:, 3] >= 3
            if "run6" in fs:
                mk &= e[:, 3] >= 6
            for f, c in (("macd", 4), ("st15", 5), ("st1h", 6)):
                if f in fs:
                    mk &= e[:, c] > 0
            rs[p] = one_slot(e, mk, k)
        rows.append(((sig_tf, fname, EXITS[k]), rs))
    good = [r for r in rows if r[1]["최근90일"] and r[1]["이전136일"]
            and all(r[1][p]["total"] > 0 and r[1][p]["pf"] > 1.1 for p in ("최근90일", "이전136일"))]
    print(f"설정 {len(rows)}개, 최근 90일과 이전 136일 둘 다 흑자(PF>1.1): {len(good)}개\n")
    fmt = lambda x, p: ("0건" if not x else f"{x['n'] / days[p]:.1f}/일 승률 {x['win']:.0%} 평균 {x['mean']:+.3f}% "
                                            f"합계 {x['total']:+.1f}% PF {x['pf']:.2f} MDD {x['mdd']:.1f}%")
    good.sort(key=lambda r: -min(r[1][p]["total"] / days[p] for p in ("최근90일", "이전136일")))
    for (tf, f, ex), rs in good[:20]:
        print(f"* {tf}분봉 ST 하락 전환 | 필터 {f} | {ex}")
        for p, x in rs.items():
            print(f"    {p:7} {fmt(x, p)}")
    print("\n필터 없이 (5분봉 / 15분봉), 청산 방식별")
    for (tf, f, ex), rs in rows:
        if f == "없음":
            print(f"  {tf}분봉 {ex:28} | " + " | ".join(f"{p} {fmt(x, p)}" for p, x in rs.items()))


if __name__ == "__main__":
    main()
