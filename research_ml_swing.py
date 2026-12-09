"""Owner 2026-12-05: "use 95% of the account but cut the stop a lot - not ATR, the candles' support / resistance".
ml_short's picks (research_ml_short_fit.py: FIND-trained ridge, top 3%) with the stop just above the swing high of
the last N closed 1h candles (+0.1%) instead of a fixed 2%; take fixed 1.5% or k x the stop distance; hold 12h.
Trades whose swing stop is under MIN or over MAX % away are skipped. Account replay, one position at a time, 10x:
margin 95% of the account, and margin sized so a stop costs RISK % of the account (capped at 95%).
Usage: python research_ml_swing.py > research_ml_swing_out.txt"""
import glob
import json
import os
from multiprocessing import Pool

import numpy as np

import research_10x as rx
import research_10x_ml as m
import research_many as rm
import research_ml_short_fit as fit

NS, BUF, HOLD, LEV = (3, 6, 12, 24), 0.1, 12, 10
TAKES = (("익절 1.5%", None, 1.5), ("익절 1R", 1.0, None), ("익절 1.5R", 1.5, None), ("익절 2R", 2.0, None))
MIN, MAX = 0.4, 3.0


def coin(path):
    """Features + per swing-N per take: net, exit time, stop distance % (nan = skipped)."""
    base = m.coin((path, [(1.5, 2.0, 12)]))
    if base is None or not len(base):
        return None
    sym = os.path.basename(path)[4:-8]
    q = np.array(json.load(open(path)), float)
    q = q[:np.nonzero(q[:, 5] > 0)[0][-1] + 1]
    t, o, h, l, c = (q[:, j] for j in range(5))
    cf = np.zeros(len(t))
    fp = os.path.join(rm.CACHE, f"fund_{sym}.json")
    if os.path.exists(fp):
        f = np.array(json.load(open(fp)), float).reshape(-1, 2)
        st = (f[:, 0] // rx.H) * rx.H - rx.H
        ix = np.searchsorted(t, st).clip(max=len(t) - 1)
        ok = t[ix] == st
        fund = np.zeros(len(t))
        fund[ix[ok]] = f[ok, 1]
        cf = np.cumsum(fund) * 100
    ev = np.searchsorted(t, base[:, 0]) - 1
    px = o[ev + 1]
    out = [base]
    for n in NS:
        stop = rm.roll(h, n, np.max)[ev] * (1 + BUF / 100)
        dist = (stop / px - 1) * 100
        for _, k, fixed in TAKES:
            take = px * (1 - (fixed if fixed else k * dist) / 100)
            net, at = np.full(len(ev), np.nan), np.full(len(ev), -1.0)
            alive = (dist >= MIN) & (dist <= MAX)
            for j in range(1, HOLD + 1):
                i = np.minimum(ev + j, len(c) - 1)
                ok = alive & (ev + j < len(c))
                hs = ok & (h[i] >= stop)
                fill = np.where(o[i] > stop, o[i], stop)
                net[hs], at[hs] = -(fill[hs] / px[hs] - 1) * 100 - rx.COST, t[i][hs]
                alive &= ~hs
                ht = ok & alive & (l[i] <= take)
                net[ht], at[ht] = (1 - take[ht] / px[ht]) * 100 - rx.COST, t[i][ht]
                alive &= ~ht
                if j == HOLD:
                    e = alive & (ev + j < len(c))
                    net[e], at[e] = -(c[i][e] / px[e] - 1) * 100 - rx.COST, t[i][e]
            got = at > 0
            ia = np.searchsorted(t, at[got])
            net[got] += cf[ia] - cf[ev[got]]  # shorts receive positive funding
            out += [net[:, None], at[:, None], dist[:, None]]
    return np.c_[tuple(out)]


def account(rows, frac):
    """rows (t entry, t exit, net %, stop %) one position at a time; frac(stop %) = margin share -> x, max DD %, streak."""
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    eq, peak, dd, free, run, worst = 1.0, 1.0, 0.0, -1, 0, 0
    for te, tx, net, sd in rows:
        if te < free:
            continue
        free = tx
        eq *= max(0.0, 1 + frac(sd) * LEV * net / 100)
        peak = max(peak, eq)
        dd = max(dd, 1 - eq / peak)
        run = run + 1 if net < 0 else 0
        worst = max(worst, run)
    return eq, dd * 100, worst


def main():
    files = sorted(glob.glob(os.path.join(rm.CACHE, "alt_*_1h.json")))
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        D = np.concatenate([p for p in pool.map(coin, files, chunksize=4) if p is not None and len(p)])
    nf, nb = len(m.FEATS), 1 + len(m.FEATS) + 4 + 1  # base: te, feats, long (net, tx), short (net, tx), crc
    te, X = D[:, 0], D[:, 1:1 + nf][:, fit.COLS]
    y0, tx0 = D[:, 3 + nf], D[:, 4 + nf]
    per = np.where(te < rx.CUT1, 0, np.where(te < rx.CUT2, 1, 2))
    tr = ~np.isnan(y0) & (per == 0)
    lo, hi = np.nanpercentile(X[tr], [1, 99], axis=0)
    pred, _ = m.ridge(np.clip(X[tr], lo, hi), y0[tr])
    P = pred(np.clip(X, lo, hi))
    pick = P >= np.quantile(P[tr], 1 - fit.Q)
    sizings = (("증거금 95%", lambda sd: 0.95), ("손절 시 계좌 -5%", lambda sd: min(0.95, 5 / (LEV * sd))),
               ("손절 시 계좌 -10%", lambda sd: min(0.95, 10 / (LEV * sd))))
    print(f"ml_short 선택 (탐색 학습, 상위 {fit.Q:.0%}), 숏, 10배, 보유 {HOLD}h, 손절 = 최근 N봉 고점 +{BUF}%, "
          f"손절폭 {MIN}~{MAX}%만\n기간: {' | '.join(rx.P_NAMES)}\n")

    def show(name, y, tx, sd):
        cells, acc = [], []
        for p in (1, 2):
            g = pick & (per == p) & ~np.isnan(y)
            k, sm, dd = rm.one_slot(np.c_[te[g], tx[g], y[g]])
            cells.append(f"{g.sum():4d}건 승 {(y[g] > 0).mean():.0%} {y[g].mean():+.3f}% 손절폭 {np.median(sd[g]):.2f}% "
                         f"1포지션 {sm:+5.0f}% MDD {dd:3.0f}")
            r = np.c_[te[g], tx[g], y[g], sd[g]]
            acc.append(" / ".join(f"{nm} x{a[0]:.2g} 낙폭 {a[1]:.0f}% 연패 {a[2]}" for nm, f in sizings
                                  for a in [account(r, f)]))
        print(f"{name}\n  검증A: {cells[0]}\n         {acc[0]}\n  검증B: {cells[1]}\n         {acc[1]}")

    show("기존: 손절 2% 고정, 익절 1.5%", y0, tx0, np.full(len(y0), 2.0))
    col = nb
    for n in NS:
        for tn, _, _ in TAKES:
            show(f"최근 {n}봉 고점 손절, {tn}", D[:, col], D[:, col + 1], D[:, col + 2])
            col += 3


if __name__ == "__main__":
    main()
