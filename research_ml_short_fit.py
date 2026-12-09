"""The ml_short engine's model (research_10x_ml.py / _ml2.py: the short ridge model held out of sample with every exit,
on live and delisted coins, and trained the other way round in time). Only features the bot can compute from 300 1h
candles of the coin and of BTC are kept. Checked again here (FIND-trained, top 3%), then fitted on all three periods
and written to ml_short_model.json for ml_engine.py (pure Python on the server).
Usage: python research_ml_short_fit.py"""
import glob
import json
import os
from multiprocessing import Pool

import numpy as np

import research_10x as rx
import research_10x_ml as m
import research_many as rm

KEEP = ["1h", "4h", "24h", "7일", "거래량 배수", "ATR%", "RSI", "BTC 1h", "BTC 4h", "BTC 24h", "베타", "시각 sin", "시각 cos"]
COLS = [m.FEATS.index(f) for f in KEEP]
EX = [(1.5, 2.0, 12), (2.0, 3.0, 24), (2.0, 2.0, 24)]
Q = 0.03
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml_short_model.json")


def main():
    files = sorted(glob.glob(os.path.join(rm.CACHE, "alt_*_1h.json")))
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        D = np.concatenate([p for p in pool.map(m.coin, [(f, EX) for f in files], chunksize=4) if p is not None and len(p)])
    nf = len(m.FEATS)
    te, X = D[:, 0], D[:, 1:1 + nf][:, COLS]
    per = np.where(te < rx.CUT1, 0, np.where(te < rx.CUT2, 1, 2))
    short = lambda ei: (D[:, 1 + nf + 2 * len(EX) + 2 * ei], D[:, 2 + nf + 2 * len(EX) + 2 * ei])
    print(f"숏, 지표 {len(KEEP)}개 ({', '.join(KEEP)}), 상위 {Q:.0%}\n탐색으로 학습 -> 검증A | 검증B")
    for ei, (tp, sl, hold) in enumerate(EX):
        y, tx = short(ei)
        tr = ~np.isnan(y) & (per == 0)
        lo, hi = np.nanpercentile(X[tr], [1, 99], axis=0)
        pred, _ = m.ridge(np.clip(X[tr], lo, hi), y[tr])
        P = pred(np.clip(X, lo, hi))
        pick = ~np.isnan(y) & (P >= np.quantile(P[tr], 1 - Q))
        cells = []
        for p in (0, 1, 2):
            g = pick & (per == p)
            k, sm, dd = rm.one_slot(np.c_[te[g], tx[g], y[g]])
            cells.append(f"{g.sum():5d}건 승 {(y[g] > 0).mean():.0%} {y[g].mean():+.3f}% 1포지션 {sm:+5.0f}% MDD {dd:3.0f}")
        print(f"  익절 {tp} 손절 {sl} {hold}h: " + " | ".join(cells))
    y, _ = short(0)  # the engine's exit: take 1.5% / stop 2% / 12h
    ok = ~np.isnan(y)
    lo, hi = np.nanpercentile(X[ok], [1, 99], axis=0)
    Xc = np.clip(X[ok], lo, hi)
    mu, sd = Xc.mean(0), Xc.std(0) + 1e-9
    pred, w = m.ridge(Xc, y[ok])
    cut = float(np.quantile(pred(Xc), 1 - Q))
    json.dump({"feats": KEEP, "lo": lo.tolist(), "hi": hi.tolist(), "mu": mu.tolist(), "sd": sd.tolist(),
               "w": w.tolist(), "cut": cut, "exit": {"take_pct": 1.5, "stop_pct": 2.0, "hold_hours": 12},
               "trained": "2021-12..2026-12, 647 coins incl. delisted, every 12th hour, ridge lambda 10"},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n전체 기간으로 학습해 {os.path.basename(OUT)} 저장 (기준선 {cut:+.4f}% 이상이면 숏)")
    for f, x in sorted(zip(KEEP, w[1:]), key=lambda z: -abs(z[1])):
        print(f"  {f:10s} {x:+.4f}")


if __name__ == "__main__":
    main()
