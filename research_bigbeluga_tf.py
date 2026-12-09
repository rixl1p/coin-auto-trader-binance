"""research_bigbeluga.py on other candles (owner 2026-11-30: "3m, 5m, 1h, 4h too, long and short").
Each timeframe: SPO signal and VIDYA trend on the same candles, entry at the next open, ATR14 of those candles for the
exits (E1 stop 1.5 / take 3, E2 stop 2 + trail 2), 0.14% cost. Max hold 24h (4h candles: 5 days). Periods: older ~134
days + recent 90 days in two halves; 3m has only ~60 days (130 coins), split in two halves.
Usage: python research_bigbeluga_tf.py > research_bigbeluga_tf_out.txt (UTF-8)"""
import glob, json, os
from multiprocessing import Pool

import numpy as np

import research_bigbeluga as bb
import research_many as rm

HOLD = {"3m": 480, "5m": 288, "1h": 24, "4h": 30}
WARM = 300  # VIDYA starts from 0 and ATR200 needs 200 candles


def coin(job):
    path, tf, key = job
    d = json.load(open(path))
    rows = d if key is None else d[key]
    q = np.array(rows[:-1], dtype=float)
    if len(q) < WARM + 100:
        return []
    rm.HOLD = HOLD[tf]  # settle() reads it; set here because pool workers start fresh
    x = {k: q[:, i] for k, i in (("t", 0), ("o", 1), ("h", 2), ("l", 3), ("c", 4))}
    c = x["c"]
    x["atr"] = rm.atr(x["h"], x["l"], c)
    buy, sell = bb.spo(c)
    tr = bb.vidya_trend(x["h"], x["l"], c)
    out = []
    for vi, use_trend in enumerate((True, False)):
        for s, sig in ((1, buy), (-1, sell)):
            m = sig & (tr == s) if use_trend else sig
            idx = np.nonzero(m & ~np.isnan(x["atr"]) & (np.arange(len(c)) >= WARM))[0]
            for ei, (_, ex) in enumerate(bb.EXITS):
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


def load(jobs):
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        return np.array([r for part in pool.map(coin, jobs) for r in part], dtype=float)


def report(tf, periods):
    fmt = lambda p: f"{p[0]:5}건 승 {p[1]:3.0%} 평균 {p[2]:+.3f}% PF {p[3]:.2f}"
    names = [n for n, _ in periods]
    print(f"\n========== {tf}봉 ==========")
    for vi, label in enumerate(("VIDYA 추세 + SPO", "SPO 단독")):
        for s in (1, -1):
            for ei, (en, _) in enumerate(bb.EXITS):
                parts = [rm.stat(T[(T[:, 0] == vi) & (T[:, 1] == s) & (T[:, 2] == ei), 5]) for _, T in periods]
                ok = all(p[0] >= 30 and p[2] > 0 and p[3] >= 1.1 for p in parts)
                print(f"{'✅' if ok else '  '} {'롱' if s > 0 else '숏'} {label} / {en}\n   "
                      + " | ".join(f"{n} {fmt(p)}" for n, p in zip(names, parts)))


def halves(T):
    mid = np.median(T[:, 3])
    return T[T[:, 3] < mid], T[T[:, 3] >= mid]


def main():
    for tf in ("5m", "1h", "4h"):
        O = load([(p, tf, tf) for p in sorted(glob.glob(os.path.join(rm.CACHE, "*_old90.json")))])
        R = load([(p, tf, tf) for p in sorted(glob.glob(os.path.join(rm.CACHE, "*_90d.json")))])
        a, b = halves(R)
        report(tf, [("이전", O), ("최근앞", a), ("최근뒤", b)])
    T = load([(p, "3m", None) for p in sorted(glob.glob(os.path.join(rm.CACHE, "*_3m.json")))])
    a, b = halves(T)
    report("3m", [("앞", a), ("뒤", b)])


if __name__ == "__main__":
    main()
