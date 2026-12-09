"""Owner 2026-12-05: "anything goes, just find returns (no owner rules)". All of research_10x.py's ingredients in one
model: ridge regression (numpy, no new dependency) on ~20 features, trained on FIND (2021-12..2024-06) only, then
scored on CHECK A / B it never saw. Label = net % of a fixed 10x-sized exit (take 2% / stop 2% / 24h, stop first,
cost 0.14% or COST_TP for a limit take-profit, funding paid / received). Long and short get their own model.
Trade rule: take the hours whose prediction is in the top q of FIND's predictions; one position at a time replay.
Luck test: the same pipeline trained on FIND labels shuffled - its picks should be no better than the base.
Every 12th hour of each coin is sampled (neighbouring hours are near copies) and features are known at the candle close.
Usage: python research_10x_ml.py > research_10x_ml_out.txt"""
import glob
import json
import os
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

import research_10x as rx
import research_many as rm

STEP, TP, SL, HOLD = 12, 2.0, 2.0, 24
FEATS = ["알트 1h 잔차 z", "공격매수 z", "펀딩", "펀딩 3일 합", "1h", "4h", "24h", "7일", "30일선 거리", "거래량 배수", "ATR%",
         "RSI", "BTC 1h", "BTC 4h", "BTC 24h", "BTC 50일선 위", "베타", "시각 sin", "시각 cos", "상장 후 일수(log)"]


def coin(job):
    """job = (path, [(take %, stop %, hold h), ...]) -> rows: entry time, features, then per side per exit: net, exit time."""
    path, exl = job
    sym = os.path.basename(path)[4:-8]
    q = np.array(json.load(open(path)), float)
    live = np.nonzero(q[:, 5] > 0)[0] if len(q) else []
    q = q[:live[-1] + 1] if len(live) else q[:0]
    if len(q) < 800:
        return None
    t, o, h, l, c, v, tb = (q[:, j] for j in range(7))
    fund = np.full(len(t), np.nan)
    fp = os.path.join(rm.CACHE, f"fund_{sym}.json")
    if os.path.exists(fp):
        f = np.array(json.load(open(fp)), float).reshape(-1, 2)
        st = (f[:, 0] // rx.H) * rx.H - rx.H
        ix = np.searchsorted(t, st).clip(max=len(t) - 1)
        ok = t[ix] == st
        fund[ix[ok]] = f[ok, 1]
    cf = np.cumsum(np.nan_to_num(fund)) * 100
    b = rx.btc()
    bc = np.array([b.get(int(x), np.nan) for x in t])
    pc = lambda x, k: x / rm.prev(x, k) * 100 - 100
    r, rb = c / rm.prev(c) - 1, bc / rm.prev(bc) - 1
    A, B = pd.Series(r), pd.Series(rb)
    m = lambda x: x.rolling(240, min_periods=192).mean()
    beta = ((m(A * B) - m(A) * m(B)) / (m(B * B) - m(B) ** 2)).values
    res = r - beta * rb
    z = res / pd.Series(res).rolling(240, min_periods=192).std().shift(1).values
    tbr = np.where(v > 0, tb / np.maximum(v, 1e-12), np.nan)
    tz = (tbr - pd.Series(tbr).rolling(240, min_periods=192).mean().shift(1).values) / \
        pd.Series(tbr).rolling(240, min_periods=192).std().shift(1).values
    a = rm.atr(h, l, c)
    hr = (t // rx.H) % 24
    f24 = pd.Series(np.nan_to_num(fund)).rolling(72, min_periods=1).sum().values * 100
    X = np.c_[z, tz, np.nan_to_num(fund) * 100, f24, pc(c, 1), pc(c, 4), pc(c, 24), pc(c, 168), c / rm.ema(c, 720) - 1,
              v / rm.prev(rm.roll(v, 24, np.mean)), a / c * 100, rm.rsi(c), pc(bc, 1), pc(bc, 4), pc(bc, 24),
              (bc > pd.Series(bc).ewm(span=1200, adjust=False, ignore_na=True).mean().values).astype(float), beta,
              np.sin(hr / 24 * 2 * np.pi), np.cos(hr / 24 * 2 * np.pi), np.log1p(np.arange(len(c)) / 24)]
    ev = np.arange(800 + zlib.crc32(sym.encode()) % STEP, len(c) - 1, STEP)
    ev = ev[np.isfinite(X[ev]).all(1)]
    rx.EXITS = exl
    out = [X[ev]]
    for s in (1, -1):
        for e2, net, at in rx.exits(o, h, l, c, ev, s, cf).values():
            y = np.full(len(ev), np.nan)
            y[np.searchsorted(ev, e2)] = net
            ax = np.full(len(ev), -1.0)
            ax[np.searchsorted(ev, e2)] = t[at]
            out += [y[:, None], ax[:, None]]
    return np.c_[t[ev + 1], *out, np.full(len(ev), zlib.crc32(sym.encode()))].astype(np.float64)


def ridge(X, y, lam=10.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ y)
    return lambda Xn: np.c_[np.ones(len(Xn)), (Xn - mu) / sd] @ w, w


def main():
    files = sorted(glob.glob(os.path.join(rm.CACHE, "alt_*_1h.json")))
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        parts = [p for p in pool.map(coin, [(f, [(TP, SL, HOLD)]) for f in files], chunksize=4) if p is not None and len(p)]
    D = np.concatenate(parts)
    nf = len(FEATS)
    te, X = D[:, 0], D[:, 1:1 + nf]
    per = np.where(te < rx.CUT1, 0, np.where(te < rx.CUT2, 1, 2))
    X = np.clip(X, *np.nanpercentile(X[per == 0], [1, 99], axis=0))  # outliers would steer a linear fit (FIND only)
    print(f"코인 {len(parts)}개, 표본 {len(D):,}개 (12시간마다), 청산 익절 {TP}% / 손절 {SL}% / {HOLD}h, "
          f"익절 비용 {rx.COST_TP}%\n")
    rng = np.random.default_rng(7)
    for si, (s, nm) in enumerate(((1, "롱"), (-1, "숏"))):
        y, tx = D[:, 1 + nf + 2 * si], D[:, 2 + nf + 2 * si]
        ok = ~np.isnan(y)
        base = [y[ok & (per == p)].mean() for p in (0, 1, 2)]
        print(f"=== {nm}: 기준(아무 때나) " + " | ".join(f"{rx.P_NAMES[p]} {base[p]:+.3f}%" for p in (0, 1, 2)) + " ===")
        tr = ok & (per == 0)
        for luck in (False, True):
            yy = rng.permutation(y[tr]) if luck else y[tr]
            pred, w = ridge(X[tr], yy)
            if not luck:
                top = np.argsort(-np.abs(w[1:]))[:6]
                print("  영향 큰 지표: " + ", ".join(f"{FEATS[k]} {'+' if w[1 + k] > 0 else '-'}" for k in top))
            P = pred(X)
            for qq in (0.01, 0.03, 0.1):
                cut = np.quantile(P[tr], 1 - qq)
                pick = ok & (P >= cut)
                cells = []
                for p in (0, 1, 2):
                    x = y[pick & (per == p)]
                    rows = np.c_[te[pick & (per == p)], tx[pick & (per == p)], x]
                    k, sm, dd = rm.one_slot(rows) if len(rows) else (0, 0.0, 0.0)
                    cells.append(f"{len(x):6d}건 승 {(x > 0).mean() if len(x) else 0:.0%} {x.mean() if len(x) else 0:+.3f}% "
                                 f"(1포지션 {k}건 {sm:+.0f}% MDD {dd:.0f})")
                print(f"  {'운 기준(라벨 섞음)' if luck else '모델'} 상위 {qq:.0%}: " + " | ".join(cells))
        print()


if __name__ == "__main__":
    main()
