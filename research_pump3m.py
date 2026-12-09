"""Altcoin pump / dump search on 3m candles (owner 2026-12-05: "3m / 5m, volume, Supertrend and other indicators
combined"). ~170 coins, ~60 days of 3m (history_cache/*_3m.json; BTC from the same files).
Setups (each long and short), on a closed 3m candle:
  ST3 flip    Supertrend(10,3) on 3m turns, volume >= 2x its 20-candle average
  ST5 flip    Supertrend(17,3) on 3m (the 5m one: 10 x 5/3) turns, volume >= 2x
  1h break    close beyond the last hour's (20 candles) high / low, volume >= 3x
  squeeze     Bollinger(20,2) width at its 6h low on the previous candle, close outside the band
  RSI thrust  RSI14 crosses 60 up / 40 down, volume >= 2x
  3 bars      three candles in a row the same way, each body >= 1 ATR
Conditions (each split at its 20/40/60/80% points on the FIND period): volume ratio, RSI seen from the trade's side,
ATR% (rank in 24h), 1h trend (EMA20/60 of 3m, with / against), BTC 1h move the trade's way, coin 24h move the trade's
way, distance from EMA50 in ATR, the other Supertrend agreeing, UTC hour.
Exits from the next open: E1 stop 1.5 / take 3 ATR, E2 stop 2 + trail 2 ATR; 4h limit; 0.14% cost.
A combo = setup + exit + 0-2 conditions, picked on FIND (first 50% of the time), then CHECK A / B (25% each):
n >= 150 / 50 / 50, mean > 0, PF >= 1.15 / 1.1 / 1.1, one position at a time positive in A and B. Luck baseline:
the same search with the check outcomes shuffled inside each setup / side / exit (seeds 7, 8, 9).
Usage: python research_pump3m.py > research_pump3m_out.txt"""
import glob
import json
import os
from itertools import combinations
from multiprocessing import Pool

import numpy as np

import research_many as rm

COST, HOLD, WARM = 0.14, 80, 500
EXITS = {"E1 손절1.5/익절3": (1.5, 3.0, None), "E2 손절2+추적2": (2.0, None, 2.0)}
SETUPS = ["ST3 전환+거래량2배", "ST5 전환+거래량2배", "1시간 고저 돌파+거래량3배", "볼밴 수축 후 이탈", "RSI 60/40 돌파+거래량2배", "같은 방향 장대 3연속"]
FEATS = ["거래량 배수", "RSI(방향)", "ATR% 24h 순위", "1h 추세(방향)", "BTC 1h(방향)", "24h 변동(방향)", "EMA50 거리 ATR(방향)", "다른 ST 동의", "UTC 시각"]
SIGNED = {"RSI(방향)", "1h 추세(방향)", "BTC 1h(방향)", "24h 변동(방향)", "EMA50 거리 ATR(방향)", "다른 ST 동의"}


def st(h, l, c, n, m):
    return rm.supertrend_dir(h, l, c, n, m)


def btc_series():
    q = np.array(json.load(open(os.path.join(rm.CACHE, "BTCUSDT_3m.json"))), dtype=float)
    return q[:, 0], q[:, 4] / rm.prev(q[:, 4], 20) * 100 - 100


def coin(path):
    if os.path.basename(path).startswith("BTCUSDT"):
        return np.zeros((0, 7 + len(FEATS)))
    q = np.array(json.load(open(path)), dtype=float)
    if len(q) < 3000:
        return np.zeros((0, 7 + len(FEATS)))
    x = {k: q[:, j] for k, j in (("t", 0), ("o", 1), ("h", 2), ("l", 3), ("c", 4), ("v", 5))}
    t, o, h, l, c, v = (x[k] for k in ("t", "o", "h", "l", "c", "v"))
    x["atr"] = a = rm.atr(h, l, c)
    r = rm.rsi(c)
    d3, d5 = st(h, l, c, 10, 3.0), st(h, l, c, 17, 3.0)
    vr = v / rm.prev(rm.roll(v, 20, np.mean))
    m20, sd = rm.roll(c, 20, np.mean), rm.roll(c, 20, np.std)
    bw = 4 * sd / m20
    hi, lo = rm.prev(rm.roll(h, 20, np.max)), rm.prev(rm.roll(l, 20, np.min))
    body = (c - o) / a
    flip = lambda d: ((d == 1) & (rm.prev(d) == -1), (d == -1) & (rm.prev(d) == 1))
    f3, f5 = flip(d3), flip(d5)
    sq = rm.prev(bw) <= rm.prev(rm.roll(bw, 120, np.min)) * 1.05
    up3 = (body >= 1) & (rm.prev(body) >= 1) & (rm.prev(body, 2) >= 1)
    dn3 = (body <= -1) & (rm.prev(body) <= -1) & (rm.prev(body, 2) <= -1)
    S = [(f3[0] & (vr >= 2), f3[1] & (vr >= 2)), (f5[0] & (vr >= 2), f5[1] & (vr >= 2)),
         ((c > hi) & (vr >= 3), (c < lo) & (vr >= 3)), (sq & (c > m20 + 2 * sd), sq & (c < m20 - 2 * sd)),
         ((r > 60) & (rm.prev(r) <= 60) & (vr >= 2), (r < 40) & (rm.prev(r) >= 40) & (vr >= 2)), (up3, dn3)]
    bt, b1 = btc_series()
    kb = np.clip(np.searchsorted(bt, t, "right") - 1, 0, len(bt) - 1)
    atrp = a / c
    rank = rm.roll(atrp, 480, lambda w, axis: (w <= w[:, -1:]).mean(axis))
    e20, e60, e50 = rm.ema(c, 20), rm.ema(c, 60), rm.ema(c, 50)
    trend = np.sign(e20 - e60)
    ch24 = c / rm.prev(c, 480) * 100 - 100
    rm.HOLD = HOLD
    out = []
    for si, (ls, ss) in enumerate(S):
        other = d5 if si == 0 else d3
        for s, m in ((1, ls), (-1, ss)):
            idx = np.nonzero(np.nan_to_num(m, nan=0).astype(bool) & (np.arange(len(c)) > WARM))[0]
            for ei, ex in enumerate(EXITS.values()):
                free = -1
                for i in idx:
                    if i < free or np.isnan(a[i]):
                        continue
                    res = rm.settle(x, i, s, ex)
                    if res is None:
                        break
                    f = [vr[i], s * (r[i] - 50), rank[i], s * trend[i], s * b1[kb[i]], s * ch24[i], s * (c[i] - e50[i]) / a[i],
                         s * other[i], (t[i] // 3_600_000) % 24]
                    out.append([si, s, ei, t[i + 1], t[res[1]], res[0], 0] + f)
                    free = res[1] + 1
    return np.array(out, dtype=float).reshape(-1, 7 + len(FEATS))


def stat(a):
    if len(a) == 0:
        return 0, 0.0, 0.0
    return len(a), a.mean(), a[a > 0].sum() / max(-a[a < 0].sum(), 1e-9)


def search(T, cut1, cut2, seed=None):
    rng = np.random.default_rng(seed)
    per = np.where(T[:, 3] < cut1, 0, np.where(T[:, 3] < cut2, 1, 2))
    net = T[:, 5].copy()
    found, tried = [], 0
    for si in range(len(SETUPS)):
        for s in (1, -1):
            for ei in range(len(EXITS)):
                g = (T[:, 0] == si) & (T[:, 1] == s) & (T[:, 2] == ei)
                if seed is not None:
                    for p in (1, 2):
                        ix = np.nonzero(g & (per == p))[0]
                        net[ix] = rng.permutation(T[ix, 5])
                F = T[g, 7:]
                fo = per[g] == 0
                conds = []
                for fi, nm in enumerate(FEATS):
                    col = F[fo, fi]
                    col = col[~np.isnan(col)]
                    if len(col) < 50:
                        continue
                    for qv in np.unique(np.round(np.quantile(col, [0.2, 0.4, 0.6, 0.8]), 3)):
                        conds += [(fi, ">=", qv), (fi, "<=", qv)]
                masks = [(F[:, fi] >= qv) if op == ">=" else (F[:, fi] <= qv) for fi, op, qv in conds]
                n0 = net[g]
                single = sorted(((n0[fo & mk].mean(), k) for k, mk in enumerate(masks) if (fo & mk).sum() >= 150), reverse=True)
                top = [k for _, k in single[:15]]
                for combo in [()] + [(k,) for k in top] + list(combinations(top, 2)):
                    if len(combo) == 2 and conds[combo[0]][0] == conds[combo[1]][0]:
                        continue
                    tried += 1
                    mk = np.ones(g.sum(), bool)
                    for k in combo:
                        mk &= masks[k]
                    p0 = stat(n0[fo & mk])
                    if not (p0[0] >= 150 and p0[1] > 0 and p0[2] >= 1.15):
                        continue
                    pa, pb = stat(n0[(per[g] == 1) & mk]), stat(n0[(per[g] == 2) & mk])
                    if not all(p[0] >= 50 and p[1] > 0 and p[2] >= 1.1 for p in (pa, pb)):
                        continue
                    rows = T[g][mk & (per[g] > 0)][:, [3, 4, 5]].copy()
                    rows[:, 2] = n0[mk & (per[g] > 0)]
                    slot = rm.one_slot(rows)
                    if slot[1] <= 0:
                        continue
                    label = " + ".join(f"{FEATS[conds[k][0]]} {conds[k][1]} {conds[k][2]:g}" for k in combo) or "조건 없음"
                    found.append((min(pa[1], pb[1]), SETUPS[si], s, list(EXITS)[ei], label, p0, pa, pb, slot))
    return tried, found


def main():
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        parts = pool.map(coin, sorted(glob.glob(os.path.join(rm.CACHE, "*_3m.json"))))
    T = np.concatenate([p for p in parts if len(p)])
    t0, t1 = T[:, 3].min(), T[:, 3].max()
    cut1, cut2 = t0 + (t1 - t0) * 0.5, t0 + (t1 - t0) * 0.75
    print(f"3분봉 거래 후보 {len(T):,}건 (코인 {sum(1 for p in parts if len(p))}개)\n")
    print("=== 셋업 단독 (조건 없음) ===")
    per = np.where(T[:, 3] < cut1, 0, np.where(T[:, 3] < cut2, 1, 2))
    for si, nm in enumerate(SETUPS):
        for s in (1, -1):
            for ei, en in enumerate(EXITS):
                g = (T[:, 0] == si) & (T[:, 1] == s) & (T[:, 2] == ei)
                ps = [stat(T[g & (per == p), 5]) for p in (0, 1, 2)]
                print(f"{'롱' if s > 0 else '숏'} {nm} / {en}: " + " | ".join(f"{lbl} {p[0]}건 {p[1]:+.3f}% PF {p[2]:.2f}"
                                                                         for lbl, p in zip(("탐색", "검증A", "검증B"), ps)))
    for seed in (7, 8, 9):
        print(f"\n운 기준 (검증 결과 섞음, seed {seed}): 통과 {len(search(T, cut1, cut2, seed)[1])}개", flush=True)
    tried, found = search(T, cut1, cut2)
    print(f"진짜: 시험 {tried:,}개, 통과 {len(found)}개\n")
    for _, nm, s, ex, label, p0, pa, pb, slot in sorted(found, key=lambda f: -f[0])[:30]:
        print(f"{'롱' if s > 0 else '숏'} {nm} + {label} / {ex}\n   탐색 {p0[0]}건 {p0[1]:+.3f}% PF {p0[2]:.2f} | "
              f"검증A {pa[0]}건 {pa[1]:+.3f}% PF {pa[2]:.2f} | 검증B {pb[0]}건 {pb[1]:+.3f}% PF {pb[2]:.2f} | "
              f"검증 1포지션 {slot[0]}건 합 {slot[1]:+.0f}% MDD {slot[2]:.0f}%")


if __name__ == "__main__":
    main()
