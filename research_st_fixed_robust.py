"""Robustness of research_st_fixed.py's short survivors: Supertrend 3m / 5m down-flip short when BTC's last hour is
down and the coin is calm (3m ATR% low). Thresholds moved around the found values; each cell = FIND | CHECK A | CHECK B
mean per trade and win rate. A real edge stays positive across neighbours, a lucky one only at the exact value.
Usage: python research_st_fixed_robust.py > research_st_fixed_robust_out.txt"""
import glob
import os
from multiprocessing import Pool

import numpy as np

import research_many as rm
import research_st_fixed as sf


def main():
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        parts = pool.map(sf.coin, sorted(glob.glob(os.path.join(rm.CACHE, "*_3m.json"))))
    T = np.concatenate([p for p in parts if len(p)])
    t0, t1 = T[:, 3].min(), T[:, 3].max()
    per = np.where(T[:, 3] < t0 + (t1 - t0) * 0.5, 0, np.where(T[:, 3] < t0 + (t1 - t0) * 0.75, 1, 2))
    fi = {nm: 7 + k for k, nm in enumerate(sf.FEATS)}
    btc, atrp = T[:, fi["BTC 1h(방향)"]], T[:, fi["3분 ATR%"]]
    for si, setup in enumerate(sf.SETUPS):
        for ei, ex in enumerate(sf.EXITS):
            print(f"\n=== 숏 {setup} / {ex} (BTC 1h 하락폭 x ATR% 상한) ===")
            g = (T[:, 0] == si) & (T[:, 1] == -1) & (T[:, 2] == ei)
            for b in (None, 0.0, 0.3, 0.5, 1.0):  # btc column is signed the trade's way: short wants BTC down = positive
                for cap in (0.15, 0.2, 0.25, 0.3, None):
                    m = g & ((btc >= b) if b is not None else True) & ((atrp <= cap) if cap is not None else True)
                    cells = []
                    for p in (0, 1, 2):
                        x = T[m & (per == p), 5]
                        cells.append(f"{len(x):5d}건 승{(x > 0).mean() if len(x) else 0:4.0%} {x.mean() if len(x) else 0:+.3f}%")
                    bl = "BTC 무관" if b is None else f"BTC 1h <= -{b}%"
                    cl = "ATR 무관" if cap is None else f"ATR% <= {cap}"
                    print(f"  {bl:13s} {cl:12s}: " + " | ".join(cells))


if __name__ == "__main__":
    main()
