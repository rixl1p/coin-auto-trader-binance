"""Owner's request (2026-11-28): trades keep losing - find out why, then fix entries or widen stops, and close a trade
that only moves sideways or whose trend turns instead of holding it to the stop. Replays the two live entries with
their live exits plus hold-management rules, one position at a time, stop first when one candle hits both, 0.14% cost:
- pullback breakout (live rules, chart stop, TP 3 x 15m ATR): 5m candles, recent 90 days + an older 103 days
- short engine (score 70+, stop >= 1.5 x 15m ATR, TP 2 x stop): 1m candles, 30 days x 40 coins (only data there is)
Rules: 15m / 5m close back through EMA20 against the trade -> exit; sideways: N minutes in and never +0.5 R ahead ->
exit; break-even: once +1 R ahead the stop moves to the entry; and the wider stop (1.5 ATR) for the pullback.
Usage: python research_hold.py > out.txt   (UTF-8)"""
import bisect, glob, json, os
from multiprocessing import Pool

import numpy as np

import research_combo as rc
import research_exits as rx
import research_pattern
import short_engine as se
from research_mom import atr_s, ema_s
from research_short import COOL, MAX_HOLD, buckets

RULES = ["지금 (손절·익절만)", "+ 15분봉 EMA20 반대로 닫히면 청산", "+ 5분봉 EMA20 반대로 닫히면 청산",
         "+ 횡보 1시간 (0.5R도 못 가면 청산)", "+ 횡보 2시간", "+ 1R 가면 본절", "+ 본절 + 15분봉 EMA20",
         "+ 횡보 2시간 + 본절", "+ 수익 중 1시간 넘으면 청산", "+ 수익 중 2시간 넘으면 청산", "+ 수익 중 4시간 넘으면 청산"]


def walk(n, hi, lo, cl, t, s, stop_px, tp_px, step_min, e15=None, e5=None, flat_min=None, be=False, cap=None,
         slow=None):
    """Net % and bars held for one trade on candles (hi, lo, cl) from index t. e15 / e5: index -> True when a 15m /
    5m candle just closed through EMA20 against the trade. R = entry-to-stop distance."""
    px, best = cl[t], cl[t]
    r = abs(px - stop_px)
    stp = stop_px
    for j in range(t + 1, min(t + 1 + cap, n)):
        bad, good = (lo[j], hi[j]) if s > 0 else (hi[j], lo[j])
        if s * (bad - stp) <= 0:
            return s * (stp / px - 1) * 100 - 0.14, j - t
        if s * (good - tp_px) >= 0:
            return s * (tp_px / px - 1) * 100 - 0.14, j - t
        best = good if s * (good - best) > 0 else best
        if be and s * (best - px) >= r:
            stp = max(stp, px) if s > 0 else min(stp, px)
        if (e15 and e15(j)) or (e5 and e5(j)) or \
                (flat_min and (j - t) * step_min >= flat_min and s * (best - px) < 0.5 * r):
            return s * (cl[j] / px - 1) * 100 - 0.14, j - t
        if slow and (j - t) * step_min >= slow[0] and s * (cl[j] / px - 1) * 100 >= slow[1]:  # in profit but slow
            return s * (cl[j] / px - 1) * 100 - 0.14, j - t
        if j == t + cap:
            return s * (cl[j] / px - 1) * 100 - 0.14, j - t
    return None


def variants(walk_one, e15, e5):
    return [walk_one(), walk_one(e15=e15), walk_one(e5=e5), walk_one(flat_min=60), walk_one(flat_min=120),
            walk_one(be=True), walk_one(e15=e15, be=True), walk_one(flat_min=120, be=True),
            walk_one(slow=(60, 0.3)), walk_one(slow=(120, 0.3)), walk_one(slow=(240, 0.3))]


# ---------- pullback breakout (5m) ----------
def pull_coin(job):
    path, T, S, STOP = job
    d = json.load(open(path))
    col = lambda tf, i: np.array([r[i] for r in d[tf][:-1]], dtype=float)
    T5, h5, l5, c5 = (col("5m", i) for i in (6, 2, 3, 4))
    T15, h15, l15, c15 = (col("15m", i) for i in (6, 2, 3, 4))
    a15 = np.array([x if x is not None else np.nan for x in atr_s(list(h15), list(l15), list(c15))])
    e20_15 = np.array([x if x is not None else np.nan for x in ema_s(list(c15), 20)])
    e20_5 = np.array([x if x is not None else np.nan for x in ema_s(list(c5), 20)])
    close15 = {int(x): k for k, x in enumerate(T15)}
    out = []
    for T_, s, stop in zip(T, S, STOP):
        t = int(np.searchsorted(T5, T_))
        i15 = int(np.searchsorted(T15, T_, "right")) - 1
        a = a15[i15] if i15 >= 0 else np.nan
        if np.isnan(a) or t + 2 > len(c5):
            out.append([np.nan] * (4 * len(RULES)))
            continue
        px = c5[t]
        e15 = lambda j: int(T5[j]) in close15 and s * (c15[close15[int(T5[j])]] - e20_15[close15[int(T5[j])]]) < 0
        e5 = lambda j: s * (c5[j] - e20_5[j]) < 0
        rows = []
        for stop_px in (px * (1 - s * stop / 100), px - s * max(stop / 100 * px, 1.5 * a)):  # chart / wider stop
            one = lambda **kw: walk(len(c5), h5, l5, c5, t, s, stop_px, px + s * 3 * a, 5, cap=288, **kw)
            rows += variants(one, e15, e5)
        out.append([x for r in rows for x in (r if r else (np.nan, np.nan))])
    return out


def pullback():
    ev, F, sp = research_pattern.load()
    eo, Fo, so = rc.old_events()
    for tag, label, e, FF, s in (("90d", "최근 90일", ev, F, sp), ("old90", "이전 103일", eo, Fo, so)):
        path = os.path.join(rx.CACHE, f"hold_{tag}.npy")
        m, w = rc.setup(e, FF, s)
        mk = rc.mask_for(e, FF, m, w, rx.NOW, rc.EMA["5m+15m (지금)"], None, "")
        if not os.path.exists(path):
            names = list(np.load(os.path.join(rx.CACHE, "grid_events.npz" if tag == "90d" else "old_events.npz"))["names"])
            idx = np.nonzero(mk)[0]
            jobs, order = [], []
            for ci, n in enumerate(names):
                sel = idx[e[idx, 1] == ci]
                if len(sel):
                    jobs.append((os.path.join(rx.CACHE, f"{n}_{tag}.json"), e[sel, 0], e[sel, 2], e[sel, rx.COLS.index("stop")]))
                    order.append(sel)
            with Pool(max(1, os.cpu_count() - 1)) as pool:
                parts = pool.map(pull_coin, jobs)
            X = np.full((len(e), 4 * len(RULES)), np.nan)
            for sel, p in zip(order, parts):
                X[sel] = np.array(p)
            np.save(path, X)
        X = np.load(path)
        days = (e[:, 0].max() - e[:, 0].min()) / 86_400_000
        print(f"\n눌림 돌파 (실거래 규칙, 익절 ATR 3배), {label}")
        for half, stop_name in enumerate(("차트 손절 (지금)", "손절 최소 ATR 1.5배")):
            for k, name in enumerate(RULES):
                c = 2 * (half * len(RULES) + k)
                r = rx.one_slot(e, mk, X[:, c], X[:, c + 1])
                print(f"  {stop_name:14} {name:28} {r['n'] / days:.1f}/일 승률 {r['win']:.0%} 평균 {r['mean']:+.3f}% "
                      f"합계 {r['total']:+.1f}% MDD {r['mdd']:.1f}% 보유 중간 {r['hold']:.0f}분")


# ---------- short engine (1m) ----------
def short_coin(job):
    sym, path, btc_path = job
    load = lambda p: [[r[0], r[1], r[2], r[3], r[4], r[5], r[0] + 59_999, r[7], 0, 0, r[6]] for r in json.load(open(p))]
    r1 = load(path)
    btc = {r[0]: r[4] for r in json.load(open(btc_path))}
    tf = {m: buckets(r1, m) for m in (5, 15, 60)}
    hi, lo, cl = ([r[k] for r in r1] for k in (2, 3, 4))
    ends = {m: {e: k for k, e in enumerate(tf[m][1])} for m in (5, 15)}
    ema = {m: ema_s([c[4] for c in tf[m][0]], 20) for m in (5, 15)}
    closes = {m: [c[4] for c in tf[m][0]] for m in (5, 15)}
    max_stop = 2.0 if sym in ("BTCUSDT", "ETHUSDT") else 4.0
    se.STOP_FLOOR_ATR, se.TP_R = 1.5, 2.0
    busy, out = [0] * len(RULES), []
    for i in range(30, len(r1) - 1):
        n = {m: bisect.bisect_right(tf[m][1], i) for m in tf}
        if n[5] < 100 or n[15] < 100 or n[60] < 50:
            continue
        k = {"1m": r1[i - 30:i + 1], "5m": tf[5][0][n[5] - 100:n[5]], "15m": tf[15][0][n[15] - 100:n[15]],
             "1h": tf[60][0][n[60] - 50:n[60]]}
        t, b15 = r1[i][0], btc.get(r1[i][0] - 900_000)
        btc_move = (btc[t] / b15 - 1) * 100 if t in btc and b15 else 0.0
        if all(i < b for b in busy):
            continue
        x, st, setups, _, sc, _, _ = se.scan(sym, k, btc_move, None, t + 60_000)
        if sc < se.ENTER_SCORE or not setups:
            continue
        stop = None
        for name, entry_type, stop_px, _ in setups:
            stop, no = se.plan(x, entry_type, stop_px, max_stop)
            if not no:
                break
            stop = None
        if stop is None:
            continue
        px = cl[i]
        against = lambda m: (lambda j: j in ends[m] and ema[m][ends[m][j]] is not None
                             and closes[m][ends[m][j]] > ema[m][ends[m][j]])  # short: close above EMA20
        one = lambda **kw: walk(len(cl), hi, lo, cl, i, -1, px * (1 + stop / 100), px * (1 - se.tp_for(stop) / 100), 1,
                                cap=MAX_HOLD, **kw)
        for v, res in enumerate(variants(one, against(15), against(5))):
            if i >= busy[v] and res:
                busy[v] = max(i + res[1], i + COOL)
                out.append((v, t, res[0], res[1]))  # walk() already took the 0.14% (= FEE + SLIP)
    return out


def short():
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache")
    paths = sorted(glob.glob(os.path.join(cache, "*_1m_30d.json")))
    btc = os.path.join(cache, "BTCUSDT_1m_30d.json")
    with Pool(min(len(paths), max(1, os.cpu_count() - 1))) as pool:
        parts = pool.map(short_coin, [(os.path.basename(p).split("_")[0], p, btc) for p in paths])
    rows = [r for p in parts for r in p]
    print("\n숏 엔진 (70점+, 손절 ATR 1.5배+, 익절 손절폭 2배), 코인 40개 30일, 1분봉")
    for v, name in enumerate(RULES):
        a = np.array([r[2] for r in sorted(rows, key=lambda r: r[1]) if r[0] == v])
        if not len(a):
            continue
        cum = np.cumsum(a)
        pf = a[a > 0].sum() / -a[a <= 0].sum() if (a <= 0).any() else 99
        print(f"  {name:28} {len(a):4}건 승률 {(a > 0).mean():.0%} 평균 {a.mean():+.3f}% 합계 {a.sum():+.1f}% PF {pf:.2f} "
              f"MDD {(np.maximum.accumulate(cum) - cum).max():.1f}% 보유 중간 {np.median([r[3] for r in rows if r[0] == v]):.0f}분")


if __name__ == "__main__":
    pullback()
    short()
