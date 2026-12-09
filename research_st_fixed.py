"""Owner 2026-12-05: "on alts with some volatility, a Supertrend 3m / 5m line break taking ~20-30% at 15x wins
often - find it, long and short, with whatever indicators". So the exits are fixed PRICE %: take +1.5% / +2%
(= 22-30% of margin at 15x), stop 1% / 1.5% / 2%, 4h limit, stop first, 0.14% cost; win rate shown.
Setups on closed 3m candles (~170 coins, ~60 days): Supertrend(10,3) 3m flip, the 5m one (17,3 on 3m) flip, and
both pointing the new way within 3 candles. Conditions as research_pump3m.py plus 3m ATR% itself and ADX14.
Same FIND 50% / CHECK A 25% / CHECK B 25% split, luck baseline (shuffled check outcomes, seeds 7-9).
Usage: python research_st_fixed.py > research_st_fixed_out.txt"""
import glob
import json
import os
from multiprocessing import Pool

import numpy as np

import research_many as rm
import research_pump3m as rp

COST, HOLD, WARM = 0.14, 80, 500
EXITS = {f"익절 {tp}% / 손절 {sl}%": (tp, sl) for tp, sl in ((1.5, 1.0), (1.5, 1.5), (2.0, 1.0), (2.0, 1.5), (2.0, 2.0))}
SETUPS = ["3분 ST 전환", "5분 ST 전환", "3분·5분 ST 같이 전환"]
FEATS = rp.FEATS + ["3분 ATR%", "ADX 3분"]


def leg(o, h, l, c, i, s, tp, sl):
    e = i + 1
    px = o[e]
    take, stop = px * (1 + s * tp / 100), px * (1 - s * sl / 100)
    end = min(len(c), e + HOLD)
    for k in range(e, end):
        bad, good = (l[k], h[k]) if s > 0 else (h[k], l[k])
        if s * (bad - stop) <= 0:
            fill = stop if s * (o[k] - stop) > 0 else o[k]
            return s * (fill / px - 1) * 100 - COST, k
        if s * (good - take) >= 0:
            return tp - COST, k
    return s * (c[end - 1] / px - 1) * 100 - COST, end - 1


def coin(path):
    if os.path.basename(path).startswith("BTCUSDT"):
        return np.zeros((0, 7 + len(FEATS)))
    q = np.array(json.load(open(path)), dtype=float)
    if len(q) < 3000:
        return np.zeros((0, 7 + len(FEATS)))
    t, o, h, l, c, v = (q[:, j] for j in range(6))
    a = rm.atr(h, l, c)
    r = rm.rsi(c)
    adx = rm.adx_di(h, l, c)[0]
    d3, d5 = rm.supertrend_dir(h, l, c, 10, 3.0), rm.supertrend_dir(h, l, c, 17, 3.0)
    vr = v / rm.prev(rm.roll(v, 20, np.mean))
    flip = lambda d: ((d == 1) & (rm.prev(d) == -1), (d == -1) & (rm.prev(d) == 1))
    f3, f5 = flip(d3), flip(d5)
    recent = lambda m: rm.roll(m.astype(float), 3, np.max) == 1
    both = (((f3[0] & recent(f5[0])) | (f5[0] & recent(f3[0]))) & (d3 == 1) & (d5 == 1),
            ((f3[1] & recent(f5[1])) | (f5[1] & recent(f3[1]))) & (d3 == -1) & (d5 == -1))
    S = [f3, f5, both]
    bt, b1 = rp.btc_series()
    kb = np.clip(np.searchsorted(bt, t, "right") - 1, 0, len(bt) - 1)
    atrp = a / c
    rank = rm.roll(atrp, 480, lambda w, axis: (w <= w[:, -1:]).mean(axis))
    e20, e60, e50 = rm.ema(c, 20), rm.ema(c, 60), rm.ema(c, 50)
    trend = np.sign(e20 - e60)
    ch24 = c / rm.prev(c, 480) * 100 - 100
    out = []
    for si, (ls, ss) in enumerate(S):
        other = d5 if si == 0 else d3
        for s, m in ((1, ls), (-1, ss)):
            idx = np.nonzero(np.nan_to_num(m, nan=0).astype(bool) & (np.arange(len(c)) > WARM))[0]
            for ei, (tp, sl) in enumerate(EXITS.values()):
                free = -1
                for i in idx:
                    if i < free or i + 2 >= len(c) or np.isnan(a[i]):
                        continue
                    net, k = leg(o, h, l, c, i, s, tp, sl)
                    f = [vr[i], s * (r[i] - 50), rank[i], s * trend[i], s * b1[kb[i]], s * ch24[i], s * (c[i] - e50[i]) / a[i],
                         s * other[i], (t[i] // 3_600_000) % 24, atrp[i] * 100, adx[i]]
                    out.append([si, s, ei, t[i + 1], t[k], net, 0] + f)
                    free = k + 1
    return np.array(out, dtype=float).reshape(-1, 7 + len(FEATS))


def main():
    rp.SETUPS, rp.EXITS, rp.FEATS = SETUPS, EXITS, FEATS
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        parts = pool.map(coin, sorted(glob.glob(os.path.join(rm.CACHE, "*_3m.json"))))
    T = np.concatenate([p for p in parts if len(p)])
    t0, t1 = T[:, 3].min(), T[:, 3].max()
    cut1, cut2 = t0 + (t1 - t0) * 0.5, t0 + (t1 - t0) * 0.75
    per = np.where(T[:, 3] < cut1, 0, np.where(T[:, 3] < cut2, 1, 2))
    print(f"후보 {len(T):,}건, 코인 {sum(1 for p in parts if len(p))}개. 15배면 가격 1% = 증거금 15%\n")
    print("=== 셋업 단독: 승률 / 거래당 (탐색 | 검증A | 검증B) ===")
    for si, nm in enumerate(SETUPS):
        for s in (1, -1):
            for ei, en in enumerate(EXITS):
                g = (T[:, 0] == si) & (T[:, 1] == s) & (T[:, 2] == ei)
                cells = []
                for p in (0, 1, 2):
                    x = T[g & (per == p), 5]
                    cells.append(f"{len(x)}건 승 {(x > 0).mean() if len(x) else 0:.0%} {x.mean() if len(x) else 0:+.3f}%")
                print(f"{'롱' if s > 0 else '숏'} {nm} / {en}: " + " | ".join(cells))
    for seed in (7, 8, 9):
        print(f"\n운 기준 (seed {seed}): 통과 {len(rp.search(T, cut1, cut2, seed)[1])}개", flush=True)
    tried, found = rp.search(T, cut1, cut2)
    print(f"진짜: 시험 {tried:,}개, 통과 {len(found)}개\n")
    for _, nm, s, ex, label, p0, pa, pb, slot in sorted(found, key=lambda f: -f[0])[:30]:
        print(f"{'롱' if s > 0 else '숏'} {nm} + {label} / {ex}\n   탐색 {p0[0]}건 {p0[1]:+.3f}% PF {p0[2]:.2f} | "
              f"검증A {pa[0]}건 {pa[1]:+.3f}% PF {pa[2]:.2f} | 검증B {pb[0]}건 {pb[1]:+.3f}% PF {pb[2]:.2f} | "
              f"검증 1포지션 {slot[0]}건 합 {slot[1]:+.0f}% MDD {slot[2]:.0f}%")


if __name__ == "__main__":
    main()
