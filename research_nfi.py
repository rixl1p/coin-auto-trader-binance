"""NostalgiaForInfinity X8 (owner 2026-12-03: "try NFI"). Re-written from reading its source; none of its code runs.
NFI X8 = ~60 long entry conditions on 5m candles, each a short core rule behind hundreds of lines of protections, plus
profit-based exits with no fixed stop (stoploss -0.99, a 'doom' stop at 20% of the 3x-leveraged stake, rebuys/DCA).
Re-written here: the core 'Logic' block of the default-enabled main conditions 1-6 (normal), 21 (pump), 41 (quick),
101 (rapid), 120 (grind) - the protections and the rebuy/grind position management are NOT re-written.
Data: history_cache 5m (+15m, 1h built from it), 208 coins, older 136 days / recent 90 days; entry at the next 5m open.
Exits: S1 stop 1.5 ATR / take 2 ATR (ours); N1 NFI-like: take +3%, stop -6.7% (doom 20% of a 3x stake), 48h;
N2 take +2%, stop -10%, 72h. 0.14% cost, stop first; one position at a time replayed too.
Usage: python research_nfi.py > research_nfi_out.txt   (UTF-8)"""
import glob, json, os
from multiprocessing import Pool

import numpy as np

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache")
COST, M5 = 0.14, 300_000
CONDS = ["#1 normal", "#2 normal", "#3 normal", "#4 normal", "#5 normal", "#6 normal", "#21 pump", "#41 quick",
         "#101 rapid", "#120 grind", "아무 조건이나 (OR)"]
EXITS = ["S1 손절1.5ATR/익절2ATR", "N1 익절+3%/손절-6.7%/48h", "N2 익절+2%/손절-10%/72h"]


def ema(x, n):
    out, a, v = np.empty(len(x)), 2 / (n + 1), x[0]
    for i in range(len(x)):
        v += a * (x[i] - v)
        out[i] = v
    return out


def sma(x, n):
    out = np.full(len(x), np.nan)
    cs = np.cumsum(np.r_[0, x])
    out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out


def roll(x, n, f):
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1:] = f(np.lib.stride_tricks.sliding_window_view(x, n), axis=1)
    return out


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    u = w = 0.0
    out = np.empty(len(c))
    for i in range(len(c)):
        u += (max(d[i], 0) - u) / n
        w += (max(-d[i], 0) - w) / n
        out[i] = 100 - 100 / (1 + u / w) if w else 100.0
    return out


def aroon(h, l, n=14):
    hi = roll(h, n + 1, lambda w, axis: np.argmax(w, axis))
    lo = roll(l, n + 1, lambda w, axis: np.argmin(w, axis))
    return 100 * hi / n, 100 * lo / n


def stochrsi_k(c):
    r = rsi(c, 14)
    lo, hi = roll(r, 14, np.min), roll(r, 14, np.max)
    k = np.nan_to_num((r - lo) / np.maximum(hi - lo, 1e-12) * 100)
    return sma(k, 3)


def agg(q, k):
    """5m rows -> k x 5m candles (complete groups aligned to clock), with the 5m index where each closes."""
    t = q[:, 0]
    start = np.argmax((t // M5) % k == 0)
    n = (len(q) - start) // k
    g = q[start:start + n * k].reshape(n, k, -1)
    out = np.column_stack([g[:, 0, 0], g[:, 0, 1], g[:, :, 2].max(1), g[:, :, 3].min(1), g[:, -1, 4], g[:, :, 5].sum(1)])
    close_idx = start + np.arange(n) * k + k - 1
    return out, close_idx


def align(vals, close_idx, n):
    """Value of the last higher-timeframe candle closed by each 5m candle."""
    out = np.full(n, np.nan)
    j = np.searchsorted(close_idx, np.arange(n), "right") - 1
    ok = j >= 0
    out[ok] = vals[j[ok]]
    return out


def coin(path):
    sym = os.path.basename(path).split("_")[0]
    oldp = os.path.join(CACHE, f"{sym}_old90.json")
    if not os.path.exists(oldp):
        return None
    new, old = json.load(open(path)), json.load(open(oldp))
    rows = {r[0]: r for r in old.get("5m", []) + new.get("5m", [])[:-1]}
    if len(rows) < 8000:
        return None
    q = np.array([rows[k][:6] for k in sorted(rows)], float)
    t, o, h, l, c = (q[:, i] for i in range(5))
    n = len(c)
    rec = new["5m"][0][0]
    e9, e12, e16, e20, e26, e50, e200 = (ema(c, k) for k in (9, 12, 16, 20, 26, 50, 200))
    s16 = sma(c, 16)
    m20, sd20 = sma(c, 20), roll(c, 20, np.std)
    bbl = m20 - 2 * sd20
    r3, r4, r14, r20 = rsi(c, 3), rsi(c, 4), rsi(c, 14), rsi(c, 20)
    au, ad = aroon(h, l)
    sk = stochrsi_k(c)
    wr = (roll(h, 14, np.max) - c) / np.maximum(roll(h, 14, np.max) - roll(l, 14, np.min), 1e-12) * -100
    q15, i15 = agg(q, 3)
    au15 = align(aroon(q15[:, 2], q15[:, 3])[0], i15, n)
    q1h, i1h = agg(q, 12)
    s16_1h = align(sma(q1h[:, 4], 16), i1h, n)
    sh = lambda x, k=1: np.r_[np.full(k, np.nan), x[:-k]]
    gap, gap1 = e26 - e12, sh(e26 - e12)
    with np.errstate(invalid="ignore"):
        C = [
            (e26 > e12) & (gap > c * 0.034) & (gap1 > c / 100) & (c < bbl * 0.999),
            (au < 30) & (sk < 30) & (au15 < 50) & (c < e20 * 0.948),
            (r20 < sh(r20)) & (r4 < 45) & (r14 > 30) & (au < 20) & (sk < 20) & (c < s16 * 0.965) & (c < s16_1h * 0.985),
            (au < 25) & (au15 < 25) & (c < e9 * 0.946) & (c < e20 * 0.960),
            (r3 < 50) & (au < 25) & (sk < 30) & (e26 > e12) & (gap > c * 0.020) & (gap1 > c / 100),
            (r20 < sh(r20)) & (r3 < 46) & (au < 25) & (sk < 20) & (au15 < 50) & (c < s16 * 0.960),
            (au < 25) & (sk < 20) & (au15 < 50) & (c < e16 * 0.960) & ((e50 - e200) / c * 100 > 6.0),
            (r3 > 5) & (r14 < 36) & (au < 25) & (ad > 75) & (e9 < e26 * 0.960),
            (r3 > 3) & (r14 < 36) & (au < 25) & (sk < 20) & (c < s16 * 0.946) & (au15 < 50),
            (sk < 20) & (wr < -80) & (au < 25) & (c < e20 * 0.978),
        ]
    C.append(np.logical_or.reduce(C))
    tr = np.maximum(h - l, np.maximum(abs(h - sh(c)), abs(l - sh(c))))
    A = ema(np.nan_to_num(tr), 27)  # ~ Wilder 14
    out = []
    for ci, m in enumerate(C):
        m = np.nan_to_num(m).astype(bool)
        m[:400] = False
        for ei in range(3):
            free = -1
            for i in np.nonzero(m)[0]:
                if i < free or i + 1 >= n:
                    continue
                e = i + 1
                px = o[e]
                if ei == 0:
                    stop, take, hold = px - 1.5 * A[i], px + 2 * A[i], 576
                elif ei == 1:
                    stop, take, hold = px * 0.933, px * 1.03, 576
                else:
                    stop, take, hold = px * 0.90, px * 1.02, 864
                net, j = None, min(e + hold, n) - 1
                for k in range(e, min(e + hold, n)):
                    if l[k] <= stop:
                        net, j = (stop / px - 1) * 100, k
                        break
                    if h[k] >= take:
                        net, j = (take / px - 1) * 100, k
                        break
                if net is None:
                    net = (c[j] / px - 1) * 100
                out.append((ci, ei, t[e] >= rec, t[e], t[j], net - COST))
                free = j + 1
    return out


def one_slot(rows):
    free, tot, peak, mdd, n = 0, 0.0, 0.0, 0.0, 0
    for te, tx, net in sorted(rows):
        if te < free:
            continue
        free, n, tot = tx, n + 1, tot + net
        peak, mdd = max(peak, tot), max(mdd, peak - tot)
    return n, tot, mdd


def main():
    paths = sorted(glob.glob(os.path.join(CACHE, "*_90d.json")))
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        rows = [r for part in pool.map(coin, paths) if part for r in part]
    R = np.array([r[:3] + (r[5],) for r in rows], dtype=float)
    T = [(r[3], r[4], r[5]) for r in rows]
    print("NostalgiaForInfinity X8 핵심 진입 조건 (보호 조건·추가 매수 없이), 5분봉, 코인 208개, 수수료 0.14%\n")
    for ci, name in enumerate(CONDS):
        for ei, ex in enumerate(EXITS):
            parts = []
            for rec in (0, 1):
                sel = (R[:, 0] == ci) & (R[:, 1] == ei) & (R[:, 2] == rec)
                nets = R[sel, 3]
                if not len(nets):
                    parts.append("0건")
                    continue
                pf = nets[nets > 0].sum() / max(-nets[nets < 0].sum(), 1e-9)
                s = one_slot([T[k] for k in np.nonzero(sel)[0]])
                parts.append(f"{len(nets):5}건 승률 {np.mean(nets > 0):.0%} 평균 {nets.mean():+.3f}% PF {pf:.2f} "
                             f"1포 {s[0]}건 {s[1]:+.0f}% MDD {s[2]:.0f}%")
            print(f"  {name:16} {ex:24} | 이전 {parts[0]} | 최근 {parts[1]}")


if __name__ == "__main__":
    main()
