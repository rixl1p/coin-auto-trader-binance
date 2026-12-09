"""Robustness of research_10x_ml.py's short model (the only side that held out of sample):
  1. other exits (take / stop / hold) - a real pattern should not need one exact exit
  2. live coins vs delisted coins separately
  3. trained on CHECK A instead, scored on FIND and CHECK B (the other way round in time)
  4. only features the bot can compute from its 300 1h candles (no 30-day EMA, no listing age, no funding)
Short picks = top 3% of the training period's predictions. Usage: python research_10x_ml2.py > research_10x_ml2_out.txt"""
import glob
import json
import os
import zlib
from multiprocessing import Pool

import numpy as np

import research_10x as rx
import research_10x_ml as m
import research_many as rm

EX = [(2.0, 2.0, 24), (1.5, 2.0, 12), (1.5, 1.5, 12), (3.0, 3.0, 24), (2.0, 3.0, 24), (3.0, 2.0, 72)]
NF = len(m.FEATS)
BOT = [k for k, f in enumerate(m.FEATS) if f not in ("30일선 거리", "상장 후 일수(log)", "펀딩", "펀딩 3일 합")]


def report(tag, D, per, cols, ei, train, sel=None, q=0.03):
    te, X = D[:, 0], D[:, 1:1 + NF][:, cols]
    y = D[:, 1 + NF + 2 * len(EX) + 2 * ei]  # short side block comes after the long block
    tx = D[:, 2 + NF + 2 * len(EX) + 2 * ei]
    ok = ~np.isnan(y)
    tr = ok & np.isin(per, train)
    lo, hi = np.nanpercentile(X[tr], [1, 99], axis=0)
    X = np.clip(X, lo, hi)
    pred, _ = m.ridge(X[tr], y[tr])
    P = pred(X)
    pick = ok & (P >= np.quantile(P[tr], 1 - q))
    if sel is not None:
        pick &= sel
    cells = []
    for p in (0, 1, 2):
        g = pick & (per == p)
        x = y[g]
        k, sm, dd = rm.one_slot(np.c_[te[g], tx[g], x]) if g.any() else (0, 0.0, 0.0)
        mark = "*" if p in train else " "
        cells.append(f"{mark}{len(x):5d}건 승 {(x > 0).mean() if len(x) else 0:.0%} {x.mean() if len(x) else 0:+.3f}% "
                     f"1포지션 {sm:+5.0f}% MDD {dd:3.0f}")
    print(f"  {tag:34s}: " + " | ".join(cells))


def main():
    files = sorted(glob.glob(os.path.join(rm.CACHE, "alt_*_1h.json")))
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        D = np.concatenate([p for p in pool.map(m.coin, [(f, EX) for f in files], chunksize=4) if p is not None and len(p)])
    per = np.where(D[:, 0] < rx.CUT1, 0, np.where(D[:, 0] < rx.CUT2, 1, 2))
    dead = {zlib.crc32(s.encode()) for s in json.load(open(os.path.join(rm.CACHE, "alt_delisted.json")))}
    isdead = np.isin(D[:, -1], list(dead))
    allf = list(range(NF))
    print(f"표본 {len(D):,}개. 숏, 학습 기간 예측 상위 3%. * = 학습에 쓴 기간 (탐색 22-24 | 검증A 24-25 | 검증B 25-26)\n")
    print("1. 청산 방법별 (탐색으로 학습)")
    for ei, (tp, sl, hold) in enumerate(EX):
        report(f"익절 {tp} 손절 {sl} {hold}h", D, per, allf, ei, [0])
    print("\n2. 살아있는 코인 / 상장폐지 코인 (익절 2 손절 2 24h)")
    report("살아있는 코인만", D, per, allf, 0, [0], ~isdead)
    report("상장폐지 코인만", D, per, allf, 0, [0], isdead)
    print("\n3. 검증A로 학습 -> 탐색·검증B 점수")
    for ei in (0, 3):
        tp, sl, hold = EX[ei]
        report(f"익절 {tp} 손절 {sl} {hold}h", D, per, allf, ei, [1])
    print("\n4. 봇이 계산 가능한 지표만 (1h 300개: 30일선·상장일수·펀딩 제외)")
    for ei, (tp, sl, hold) in enumerate(EX):
        report(f"익절 {tp} 손절 {sl} {hold}h", D, per, BOT, ei, [0])
    for q in (0.01, 0.1):
        report(f"익절 2 손절 2 24h 상위 {q:.0%}", D, per, BOT, 0, [0], q=q)
    print("\n   봇용 모델 가중치 (탐색 학습, 익절 2 손절 2 24h, 표준화 후):")
    X = D[:, 1:1 + NF][:, BOT]
    y = D[:, 1 + NF + 2 * len(EX)]
    tr = ~np.isnan(y) & (per == 0)
    X = np.clip(X, *np.nanpercentile(X[tr], [1, 99], axis=0))
    _, w = m.ridge(X[tr], y[tr])
    for k in np.argsort(-np.abs(w[1:])):
        print(f"     {m.FEATS[BOT[k]]:14s} {w[1 + k]:+.4f}")


if __name__ == "__main__":
    main()
