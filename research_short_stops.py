"""Owner's question (2026-11-28): short stops sit inside normal noise (0.5 x 15m ATR, live losses OP / BIRB /
MARSCOIN). Replay the short engine (score 70+, as live) with wider ATR floors on the stop and a take-profit of either
the fixed +1.5% or a multiple of the stop. Same data and rules as research_short.py (30 days of 1m, 40 coins).
Usage: python research_short_stops.py   (UTF-8)"""
import bisect, glob, json, os
from multiprocessing import Pool

import numpy as np

import short_engine as se
from research_short import COOL, FEE, MAX_HOLD, SLIP, buckets

VARIANTS = [(0.5, None), (1.0, None), (1.5, None), (0.5, 2.0), (1.0, 2.0), (1.5, 2.0), (1.0, 3.0), (2.0, 2.0)]


def settle(r1, i, stop_pct, tp_pct):
    px = r1[i][4]
    stop, take = px * (1 + stop_pct / 100), px * (1 - tp_pct / 100)
    for j in range(i + 1, min(i + 1 + MAX_HOLD, len(r1))):
        out = (stop if r1[j][2] >= stop else take if r1[j][3] <= take
               else r1[j][4] if j == i + MAX_HOLD else None)
        if out is not None:
            return (px / out - 1) * 100 - FEE - SLIP, j - i
    return None


def run_coin(job):
    sym, path, btc_path = job
    load = lambda p: [[r[0], r[1], r[2], r[3], r[4], r[5], r[0] + 59_999, r[7], 0, 0, r[6]] for r in json.load(open(p))]
    r1 = load(path)
    btc = {r[0]: r[4] for r in json.load(open(btc_path))}
    tf = {m: buckets(r1, m) for m in (5, 15, 60)}
    max_stop = 2.0 if sym in ("BTCUSDT", "ETHUSDT") else 4.0
    busy, out = {}, []
    for i in range(30, len(r1) - 1):
        n = {m: bisect.bisect_right(tf[m][1], i) for m in tf}
        if n[5] < 100 or n[15] < 100 or n[60] < 50:
            continue
        k = {"1m": r1[i - 30:i + 1], "5m": tf[5][0][n[5] - 100:n[5]], "15m": tf[15][0][n[15] - 100:n[15]],
             "1h": tf[60][0][n[60] - 50:n[60]]}
        t, b15 = r1[i][0], btc.get(r1[i][0] - 900_000)
        btc_move = (btc[t] / b15 - 1) * 100 if t in btc and b15 else 0.0
        x, st, setups, _, sc, _, _ = se.scan(sym, k, btc_move, None, t + 60_000)
        if sc < se.ENTER_SCORE or not setups:
            continue
        for v in VARIANTS:
            if i < busy.get(v, 0):
                continue
            se.STOP_FLOOR_ATR, se.TP_R = v
            for name, entry_type, stop_px, _ in setups:  # the engine takes its first ready strategy
                stop, no = se.plan(x, entry_type, stop_px, max_stop)
                if no:
                    continue
                res = settle(r1, i, stop, se.tp_for(stop))
                if res:
                    busy[v] = max(i + res[1], i + COOL)
                    out.append((v, t, res[0], res[1], stop))
                break
    return out


def main():
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache")
    paths = sorted(glob.glob(os.path.join(cache, "*_1m_30d.json")))
    btc = os.path.join(cache, "BTCUSDT_1m_30d.json")
    with Pool(min(len(paths), max(1, os.cpu_count() - 1))) as pool:
        parts = pool.map(run_coin, [(os.path.basename(p).split("_")[0], p, btc) for p in paths])
    rows = [r for p in parts for r in p]
    print("숏 엔진 (70점 이상), 코인 40개 30일, 손절 최소폭 x 익절 방식\n")
    for v in VARIANTS:
        xs = sorted((r for r in rows if r[0] == v), key=lambda r: r[1])
        if not xs:
            print(f"  손절 ATR {v[0]}배+ / 익절 {'+1.5%' if v[1] is None else f'손절폭 {v[1]}배'}: 0건")
            continue
        a = np.array([r[2] for r in xs])
        cum = np.cumsum(a)
        pf = a[a > 0].sum() / -a[a <= 0].sum() if (a <= 0).any() else 99
        print(f"  손절 ATR {v[0]}배+ / 익절 {'+1.5%   ' if v[1] is None else f'손절폭 {v[1]}배'}: {len(a):4}건 승률 {(a > 0).mean():.0%} "
              f"평균 {a.mean():+.3f}% 합계 {a.sum():+.1f}% PF {pf:.2f} MDD {(np.maximum.accumulate(cum) - cum).max():.1f}% "
              f"손절폭 중간값 {np.median([r[4] for r in xs]):.2f}% 보유 중간값 {np.median([r[3] for r in xs]):.0f}분")


if __name__ == "__main__":
    main()
