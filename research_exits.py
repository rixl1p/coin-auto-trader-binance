"""Owner's request (2026-11-28): entries made on technical indicators should take profit / stop on technical
indicators too, not the fixed +1.5%. For every pullback breakout the live rules take now (live indicators minus 1h
EMA / 1h structure / ADX, EMA 9/21/50 stack on 5m+15m, long-wick filter), recent 90 days and an older 103 days,
settle each exit rule on the 5m candles after the entry (stop first when one candle hits both, 24h limit, 0.14% cost)
and replay one position at a time. Stop = the chart stop the bot uses (just beyond the pullback dip) unless noted.
Usage: python research_exits.py > out.txt   (UTF-8)"""
import glob, json, os
from multiprocessing import Pool

import numpy as np

import research_combo as rc
import research_pattern
from research_grid import CACHE, COLS, LIVE
from research_mom import atr_s, ema_s

COST = 0.14
NOW = {**LIVE, "f1h": None, "hl": None, "adx": None}
EXITS = ["익절 +1.5% (지금)", "익절 1.5 ATR", "익절 2 ATR", "익절 3 ATR", "익절 직전 1h 고점(저항)", "익절 24h 고점",
         "익절 15m 볼린저 상단", "15m 종가가 EMA20 깨면 청산", "5m 종가가 EMA20 깨면 청산", "ATR 2배 추적 손절",
         "손절 1.5 ATR + 익절 2 ATR", "손절 1.5 ATR + 익절 직전 1h 고점"]


def settle(h5, l5, c5, t, s, stop_px, tp_px=None, exit_fn=None, trail=None):
    """Net % and 5m bars held for one trade (s = 1 long, -1 short)."""
    px, best = c5[t], c5[t]
    for j in range(t + 1, min(t + 289, len(c5))):
        bad, good = (l5[j], h5[j]) if s > 0 else (h5[j], l5[j])
        stp = stop_px
        if trail:
            best = max(best, h5[j - 1]) if s > 0 else min(best, l5[j - 1])
            stp = max(stop_px, best - trail) if s > 0 else min(stop_px, best + trail)
        if s * (bad - stp) <= 0:
            return s * (stp / px - 1) * 100 - COST, j - t
        if tp_px is not None and s * (good - tp_px) >= 0:
            return s * (tp_px / px - 1) * 100 - COST, j - t
        if exit_fn is not None and exit_fn(j):
            return s * (c5[j] / px - 1) * 100 - COST, j - t
        if j == t + 288:
            return s * (c5[j] / px - 1) * 100 - COST, 288
    return None


def coin(job):
    path, T, S, STOP = job
    d = json.load(open(path))
    col = lambda tf, i: np.array([r[i] for r in d[tf][:-1]], dtype=float)
    T5, h5, l5, c5 = (col("5m", i) for i in (6, 2, 3, 4))
    T15, h15, l15, c15 = (col("15m", i) for i in (6, 2, 3, 4))
    T1, h1, l1 = (col("1h", i) for i in (6, 2, 3))
    a15 = np.array([x if x is not None else np.nan for x in atr_s(list(h15), list(l15), list(c15))])
    e20_15 = np.array([x if x is not None else np.nan for x in ema_s(list(c15), 20)])
    e20_5 = np.array([x if x is not None else np.nan for x in ema_s(list(c5), 20)])
    close15 = {int(x): k for k, x in enumerate(T15)}
    out = []
    for T_, s, stop in zip(T, S, STOP):
        t = int(np.searchsorted(T5, T_))
        i15 = int(np.searchsorted(T15, T_, "right")) - 1
        i1 = int(np.searchsorted(T1, T_, "right")) - 1
        a = a15[i15]
        px = c5[t]
        if np.isnan(a) or i1 < 30 or t + 2 > len(c5):
            out.append([np.nan] * (2 * len(EXITS)))
            continue
        chart_stop = px * (1 - s * stop / 100)
        atr_stop = px - s * 1.5 * a
        # nearest confirmed 1h swing extreme beyond the entry (3 bars each side), else the 24h extreme
        piv = [h1[p] if s > 0 else l1[p] for p in range(max(3, i1 - 120), i1 - 2)
               if (h1[p] == h1[p - 3:p + 4].max() if s > 0 else l1[p] == l1[p - 3:p + 4].min())]
        beyond = [x for x in piv if s * (x - px * (1 + s * 0.002)) > 0]
        day = (h5[max(0, t - 288):t + 1].max() if s > 0 else l5[max(0, t - 288):t + 1].min())
        res = None if s * (day - px * (1 + s * 0.002)) <= 0 else day
        swing = (min(beyond) if s > 0 else max(beyond)) if beyond else res
        w = c15[i15 - 19:i15 + 1]
        bb = w.mean() + s * 2 * w.std()
        fallback = px * (1 + s * 0.015)
        tp = lambda x: x if x is not None and s * (x - px) > 0 else fallback
        e15_exit = lambda j: (int(T5[j]) in close15 and s * (c15[close15[int(T5[j])]] - e20_15[close15[int(T5[j])]]) < 0)
        e5_exit = lambda j: s * (c5[j] - e20_5[j]) < 0
        rows = [settle(h5, l5, c5, t, s, chart_stop, fallback),
                settle(h5, l5, c5, t, s, chart_stop, px + s * 1.5 * a),
                settle(h5, l5, c5, t, s, chart_stop, px + s * 2 * a),
                settle(h5, l5, c5, t, s, chart_stop, px + s * 3 * a),
                settle(h5, l5, c5, t, s, chart_stop, tp(swing)),
                settle(h5, l5, c5, t, s, chart_stop, tp(res)),
                settle(h5, l5, c5, t, s, chart_stop, tp(bb)),
                settle(h5, l5, c5, t, s, chart_stop, None, e15_exit),
                settle(h5, l5, c5, t, s, chart_stop, None, e5_exit),
                settle(h5, l5, c5, t, s, chart_stop, None, None, 2 * a),
                settle(h5, l5, c5, t, s, atr_stop, px + s * 2 * a),
                settle(h5, l5, c5, t, s, atr_stop, tp(swing))]
        out.append([x for r in rows for x in (r if r else (np.nan, np.nan))])
    return out


def compute(tag, ev, mask):
    path = os.path.join(CACHE, f"exits_{tag}.npy")
    if os.path.exists(path):
        return np.load(path)
    names = list(np.load(os.path.join(CACHE, "grid_events.npz" if tag == "90d" else "old_events.npz"))["names"])
    idx = np.nonzero(mask)[0]
    jobs, order = [], []
    for ci, n in enumerate(names):
        sel = idx[ev[idx, 1] == ci]
        if len(sel):
            jobs.append((os.path.join(CACHE, f"{n}_{tag}.json"), ev[sel, 0], ev[sel, 2], ev[sel, COLS.index("stop")]))
            order.append(sel)
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        parts = pool.map(coin, jobs)
    out = np.full((len(ev), 2 * len(EXITS)), np.nan)
    for sel, p in zip(order, parts):
        out[sel] = np.array(p)
    np.save(path, out)
    return out


def one_slot(ev, mk, net, hold):
    idx = np.nonzero(mk & ~np.isnan(net))[0]
    order = idx[np.lexsort((ev[idx, 1], ev[idx, 0]))]
    free, nets, holds = 0.0, [], []
    for i in order:
        if ev[i, 0] < free:
            continue
        nets.append(net[i]); holds.append(hold[i])
        free = ev[i, 0] + hold[i] * 300_000
    a = np.array(nets)
    cum = np.cumsum(a)
    return {"n": len(a), "win": (a > 0).mean(), "mean": a.mean(), "total": a.sum(),
            "mdd": (np.maximum.accumulate(cum) - cum).max(), "hold": np.median(holds) * 5}


def main():
    ev, F, sp = research_pattern.load()
    eo, Fo, so = rc.old_events()
    sets = {}
    for tag, label, e, FF, s in (("90d", "최근90일", ev, F, sp), ("old90", "이전103일", eo, Fo, so)):
        m, w = rc.setup(e, FF, s)
        mk = rc.mask_for(e, FF, m, w, NOW, rc.EMA["5m+15m (지금)"], None, "")
        sets[label] = (e, mk, compute(tag, e, mk), (e[:, 0].max() - e[:, 0].min()) / 86_400_000)
    print("포지션 1개, 눌림 돌파 진입(지금 실거래 규칙), 비용 0.14%, 24시간 한도\n")
    for k, name in enumerate(EXITS):
        line = []
        for label, (e, mk, X, days) in sets.items():
            r = one_slot(e, mk, X[:, 2 * k], X[:, 2 * k + 1])
            line.append(f"{label} {r['n'] / days:.1f}/일 승률 {r['win']:.0%} 평균 {r['mean']:+.3f}% 합계 {r['total']:+.1f}% "
                        f"MDD {r['mdd']:.1f}% 보유 {r['hold']:.0f}분")
        print(f"{name:22} | " + " | ".join(line))


if __name__ == "__main__":
    main()
