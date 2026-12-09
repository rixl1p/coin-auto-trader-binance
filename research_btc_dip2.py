"""research_btc_dip.py's candidate under the bot's limits: beta from the last 240 1h candles (the bot keeps 300) and
the owner's BTC rule (no long while BTC's last hour is down 1%+). BTC 4h drop X%+, alt fell 2%+ less than beta says,
long, 5% stop, hold h. Usage: python research_btc_dip2.py"""
import json
import os

import numpy as np
import pandas as pd

import research_btc_alts as ra
import research_many as rm

T, _, bc, syms, O, H, L, C = ra.load()
n = len(T)
dead = np.isin(syms, json.load(open(os.path.join(rm.CACHE, "alt_delisted.json"))))
per = np.where(T < pd.Timestamp("2024-07-01").value // 10**6, 0, np.where(T < pd.Timestamp("2025-10-01").value // 10**6, 1, 2))
r, rb = C / ra.shift(C, -1) - 1, bc / ra.shift(bc, -1) - 1
pct = lambda a, b: (a / b - 1) * 100
b4, b1, a4 = pct(bc, ra.shift(bc, -4)), pct(bc, ra.shift(bc, -1)), pct(C, ra.shift(C, -4))
o1 = ra.shift(O, 1)
for win in (720, 240):
    A, B = pd.DataFrame(r.T), pd.Series(rb)
    m = lambda x: x.rolling(win, min_periods=int(win * 0.8)).mean()
    beta = (m(A.mul(B, axis=0)) - m(A).mul(m(B), axis=0)).div(m(B * B) - m(B) ** 2, axis=0).values.T
    res4 = a4 - beta * b4
    for h in (8, 12, 16):
        fwd = pct(ra.shift(C, h), o1)
        low = pct(ra.ahead(L, h, np.min), o1)
        v = np.where(low <= -5, -5, fwd) - ra.COST
        for x in (3, 3.5, 4):
            for rule in (False, True):
                mk = (-b4 >= x)[None, :] & (res4 >= 2) & ~np.isnan(v)
                if rule:
                    mk &= (b1 > -1)[None, :]
                j, t = np.nonzero(mk)
                rows = np.c_[T[t + 1], T[t + h], v[j, t]]
                sl = [rm.one_slot(rows[per[t] == p]) for p in (0, 1, 2)]
                print(f"베타 {win}h 보유 {h:2d}h BTC {x}%+ {'BTC1h규칙' if rule else '규칙없음 '} | " +
                      " | ".join(f"{k:3d}건 {sm:+5.0f}% MDD {dd:3.0f} 승 {(v[j, t][per[t] == p] > 0).mean():.0%}"
                                 for p, (k, sm, dd) in enumerate(sl)))
