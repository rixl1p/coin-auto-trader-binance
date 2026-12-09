"""Owner's request 2026-11-30: VIDYA for the trend, Smoothed Price Oscillator (SPO) for the entry trigger.
  VIDYA(n)  Chande's Variable Index Dynamic Average: v += 2/(n+1) * |CMO9|/100 * (close - v)
            trend up = close > VIDYA and VIDYA above its value 3 candles ago (down: mirror); on 15m or 1h candles
  SPO       100 * (EMA12 - EMA26) / EMA26 of the close, smoothed by EMA3; signal line = EMA9 of it
            trigger "signal" = SPO crosses its signal line, "zero" = SPO crosses 0 (in the trend's direction)
Signals on closed 15m candles, entry at the next open, exits E1 (stop 1.5 / take 3 ATR) or E2 (stop 2 + trail 2 ATR),
24h limit, 0.14% cost (research_many.settle). Periods: older ~134 days, recent 90 days in two halves; also replayed one
position at a time across all coins. Usage: python research_vidya.py > research_vidya_out.txt (UTF-8)"""
import glob, json, os
from itertools import product
from multiprocessing import Pool

import numpy as np

import research_many as rm

LENS, TFS, TRIGS = (14, 50), ("15m", "1h"), ("signal", "zero")
EXITS = list(rm.EXITS.items())[:2]
VARIANTS = list(product(LENS, TFS, TRIGS))


def vidya(c, n, m=9):
    d = np.diff(c, prepend=c[0])
    up, dn = rm.roll(np.maximum(d, 0), m, np.sum), rm.roll(np.maximum(-d, 0), m, np.sum)
    k = np.abs(up - dn) / np.where(up + dn == 0, 1e-12, up + dn)
    a, out, v = 2 / (n + 1), np.full(len(c), np.nan), np.nan
    for i in range(len(c)):
        if np.isnan(k[i]):
            continue
        v = c[i] if np.isnan(v) else v + a * k[i] * (c[i] - v)
        out[i] = v
    return out


def trend(c, n):
    v = vidya(c, n)
    return np.where((c > v) & (v > rm.prev(v, 3)), 1, np.where((c < v) & (v < rm.prev(v, 3)), -1, 0))


def coin(path):
    d = json.load(open(path))
    q = np.array(d["15m"][:-1], dtype=float)
    if len(q) < 500:
        return []
    x = {k: q[:, i] for k, i in (("t", 0), ("o", 1), ("h", 2), ("l", 3), ("c", 4))}
    c = x["c"]
    x["atr"] = rm.atr(x["h"], x["l"], c)
    e26 = rm.ema(c, 26)
    spo = rm.ema(np.nan_to_num(100 * (rm.ema(c, 12) - e26) / e26), 3)
    sig = rm.ema(np.nan_to_num(spo), 9)
    trig = {"signal": (rm.cross_up(spo, sig), rm.cross_up(sig, spo)),
            "zero": (rm.cross_up(spo, np.zeros(len(c))), rm.cross_up(np.zeros(len(c)), spo))}
    h1 = np.array(d["1h"][:-1], dtype=float)
    k1 = np.searchsorted(h1[:, 6], q[:, 6], "right") - 1
    out = []
    for vi, (n, tf, tg) in enumerate(VARIANTS):
        tr = trend(c, n) if tf == "15m" else np.where(k1 >= 0, trend(h1[:, 4], n)[np.maximum(k1, 0)], 0)
        for s, cross in ((1, trig[tg][0]), (-1, trig[tg][1])):
            idx = np.nonzero(cross & (tr == s) & ~np.isnan(x["atr"]) & (np.arange(len(c)) >= 150))[0]
            for ei, (_, ex) in enumerate(EXITS):
                free = -1
                for i in idx:
                    if i < free:
                        continue
                    r = rm.settle(x, i, s, ex)
                    if r is None:
                        break
                    out.append((vi, s, ei, x["t"][i + 1], x["t"][r[1]], r[0]))
                    free = r[1] + 1
    return out


def load(tag):
    files = sorted(glob.glob(os.path.join(rm.CACHE, f"*_{tag}.json")))
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        return np.array([r for part in pool.map(coin, files) for r in part], dtype=float)


def main():
    O, R = load("old90"), load("90d")
    mid = np.median(R[:, 3])
    fmt = lambda p: f"{p[0]:5}건 승 {p[1]:3.0%} 평균 {p[2]:+.3f}% PF {p[3]:.2f}"
    rows = []
    for vi, (n, tf, tg) in enumerate(VARIANTS):
        for s in (1, -1):
            for ei, (en, _) in enumerate(EXITS):
                mo = (O[:, 0] == vi) & (O[:, 1] == s) & (O[:, 2] == ei)
                mr = (R[:, 0] == vi) & (R[:, 1] == s) & (R[:, 2] == ei)
                parts = [rm.stat(O[mo, 5]), rm.stat(R[mr & (R[:, 3] < mid), 5]), rm.stat(R[mr & (R[:, 3] >= mid), 5])]
                ok = all(p[0] >= 30 and p[2] > 0 and p[3] >= 1.1 for p in parts)
                rows.append((ok, min(p[2] for p in parts), f"{'롱' if s > 0 else '숏'} VIDYA{n} {tf} 추세 + SPO "
                             f"{'시그널선' if tg == 'signal' else '0선'} 교차 / {en}", parts,
                             rm.one_slot(O[mo][:, [3, 4, 5]]), rm.one_slot(R[mr][:, [3, 4, 5]])))
    rows.sort(key=lambda r: (not r[0], -r[1]))
    print(f"조합 {len(rows)}개 · 세 기간 모두 이익(PF 1.1+) {sum(r[0] for r in rows)}개\n")
    for ok, _, name, parts, so, sr in rows:
        print(f"{'✅' if ok else '  '} {name}\n   이전 {fmt(parts[0])} | 최근앞 {fmt(parts[1])} | 최근뒤 {fmt(parts[2])}\n"
              f"   한 번에 1포지션: 이전 {so[0]}건 합 {so[1]:+.1f}% MDD {so[2]:.1f}% | 최근 {sr[0]}건 합 {sr[1]:+.1f}% MDD {sr[2]:.1f}%")


if __name__ == "__main__":
    main()
