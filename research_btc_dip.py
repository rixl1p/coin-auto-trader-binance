"""The one family that held in research_btc_alts.py (with delisted coins in): after BTC drops X%+ over 4 hours, buy the
alt that fell Z%+ less than its beta says (relative strength in a BTC flush), hold h hours, 5% stop. Here: thresholds
moved around, the mirror (BTC pump, short the laggard), and counted per BTC episode (first signal hour after 24 quiet
hours, so one crash is one trade) with all candidate alts averaged = what the idea is worth without coin picking.
Usage: python research_btc_dip.py > research_btc_dip_out.txt"""
import json
import os

import numpy as np
import pandas as pd

import research_btc_alts as ra
import research_many as rm

COST = ra.COST


def main():
    T, _, bc, syms, O, H, L, C = ra.load()
    n = len(T)
    dead = np.isin(syms, json.load(open(os.path.join(rm.CACHE, "alt_delisted.json"))))
    per = np.where(T < pd.Timestamp("2024-07-01").value // 10**6, 0, np.where(T < pd.Timestamp("2025-10-01").value // 10**6, 1, 2))
    r, rb = C / ra.shift(C, -1) - 1, bc / ra.shift(bc, -1) - 1
    A, B = pd.DataFrame(r.T), pd.Series(rb)
    m = lambda x: x.rolling(720, min_periods=300).mean()
    beta = (m(A.mul(B, axis=0)) - m(A).mul(m(B), axis=0)).div(m(B * B) - m(B) ** 2, axis=0).values.T
    pct = lambda a, b: (a / b - 1) * 100
    b4, a4 = pct(bc, ra.shift(bc, -4)), pct(C, ra.shift(C, -4))
    res4 = a4 - beta * b4
    o1 = ra.shift(O, 1)
    print("롱 = BTC 4시간 X% 이상 급락 때 덜 빠진 알트 매수 / 숏 = BTC 4시간 X% 이상 급등 때 덜 오른 알트 매도. 손절 5%, 비용 0.14%")
    print("에피소드 = BTC 신호 첫 시간 (24시간 조용 뒤), 그 시간 후보 알트 평균 / 1포지션 = 시간순 한 개씩\n")
    for h in (4, 12, 24):
        fwd = pct(ra.shift(C, h), o1)
        low, high = pct(ra.ahead(L, h, np.min), o1), pct(ra.ahead(H, h, np.max), o1)
        for s in (1, -1):
            v = np.where((low <= -5) if s > 0 else (high >= 5), -5, s * fwd) - COST
            for x in (3, 4, 5, 6):
                trig = (-s * b4 >= x)
                start = trig & ~np.convolve(trig, np.ones(24), "full")[:n].astype(bool)[np.r_[0, np.arange(n - 1)]]
                for z in (None, 0, 2, 4):
                    mk = trig[None, :] & ~np.isnan(v)
                    if z is not None:
                        mk &= s * res4 >= z  # alt held up better than beta (long) / rose less (short)
                    ep = [[], [], []]
                    for t in np.nonzero(start)[0]:
                        vv = v[mk[:, t], t]
                        if len(vv):
                            ep[per[t]].append(vv.mean())
                    j, t = np.nonzero(mk)
                    rows = np.c_[T[t + 1], T[t + h], v[j, t]]
                    sl = [rm.one_slot(rows[per[t] == p]) for p in (0, 1, 2)]
                    lv = [rm.one_slot(rows[(per[t] == p) & ~dead[j]])[1] for p in (0, 1, 2)]
                    zl = "전부" if z is None else f"{z}%+ 덜"
                    print(f"{'롱' if s > 0 else '숏'} BTC {x}%+ {zl:6s} {h:2d}시간 | 에피소드 " +
                          " ".join(f"{len(e):2d}회 {np.mean(e) if e else 0:+5.2f}%" for e in ep) +
                          " | 1포지션 " + " ".join(f"{k:3d}건 {sm:+5.0f}% (MDD {dd:3.0f})" for k, sm, dd in sl) +
                          " | 생존코인 " + " ".join(f"{x_:+4.0f}%" for x_ in lv))
            print()


if __name__ == "__main__":
    main()
